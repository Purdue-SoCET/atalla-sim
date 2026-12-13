"""The Atalla platform: the scheduler driving the vector core, the systolic
array, the scratchpads and DRAM.

The same parts as TPUPlatform (atalla/sysarr_tpu_system.py), put together
the way rtl/modules/system.sv puts them: the vector core's units, four
scratchpad pads with their DMA backends, DRAM, the VLSU-to-scratchpad
bridges, and the GSAU-to-systolic-array bridge. What TPUPlatform leaves to a
test harness -- deciding what each unit does and when -- the scheduler core
(scheduler/core.py) does here: it fetches and decodes the program, and in
each packet's EX cycle calls into the units (scheduler/vector.py):

    lane ops        vc.datapath.enqueue(...)
    gemm.vv, lw.vi  vc.gsau.issue(...)
    vreg.ld/st      vc.vls_units[sid].enqueue_issue(...)
    scpad.ld/st     backends[sid].driver_to_backend_start_load/store(...)

and takes their results back through writeback. The units keep their own
timing; the scheduler only routes, arbitrates and waits on their readiness.

    SchedulerCore -> VectorCore units -> VLSU bridges -> scratchpad -> backends -+
                  \\-> GSAU -> array bridge -> systolic array (MEISSA or TPU)       |
                  \\-> icache, dcache --------------------------------> bus ports -+-> DRAM

Memory is sim_ram_rr's arrangement: the icache, the dcache and the four
scratchpad backends are six masters on one DRAM channel, one burst launch a
cycle, round robin (memory/bus.py for the caches' ports). The icache
starts cold. The channel answers each burst dram_latency cycles after it
launches, or, given a RamulatorDRAM (memory/ramulator.py), when Ramulator 2's
DDR4 model completes it. With `axi`, the six masters reach DRAM through the
memory_FA26 branch's AXI bus and Ramulator wrapper instead (memory/axi.py):
a scratchpad row or a cache line is one AXI burst.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from atalla.sysarr_tpu_system import (
    PHASE_AXI, PHASE_BACKEND, PHASE_CORE, PHASE_DRAM, PHASE_HARNESS, PHASE_SPAD, PHASE_SYSARR, PHASE_VLS,
    GSAUTPUBridge, RoundRobinBackendTicker, build_tpu_platform)
from atalla.activity import ActivityProbe
from atalla.check import DependencyChecker
from atalla.profile import Profiler
from atalla.trace import TraceWriter
from atalla.sdma_log import SdmaLog
from atalla.hang import CHECK_EVERY, HANG_AFTER, SimulationHang, diagnose, progress_signature
from atalla.perf_monitor import PerfMonitor
from base.sched import CompositeClocked
from memory.axi import BEAT_BYTES, AXIBus, AXIParams, FixedLatencyDRAM
from memory.backend import Backend
from memory.bus import BusMaster
from memory.core_memory import CoreMemoryPorts
from memory.dram import DRAM, DRAM_BURST_BYTES
from scheduler.core import SchedulerCore

MASK32 = 0xFFFFFFFF


def c_entry_sregs(data: Optional[Dict[int, int]]) -> Dict[int, int]:
    """The scalar registers the functional sim's C-kernel loader sets before
    a compiled program starts (core/kernel_services.run_emulator_from_in_path):
    the stack pointer x2 a page above the highest data address, and x33 a
    page above that. Hand-written assembly kernels don't need them."""
    top = max(data) if data else 0
    stack = ((top + 0x1000) & ~0xFFF) + 0x1000
    return {2: stack, 33: stack + 0x1000}


class DramWords:
    """The data cache's word memory, over the platform's DRAM (little-endian
    32-bit words)."""

    def __init__(self, dram: DRAM):
        self.dram = dram

    def read(self, addr: int) -> int:
        return int.from_bytes(self.dram.read(int(addr) & ~3, 4), "little")

    def write(self, addr: int, value: int) -> None:
        self.dram.write(int(addr) & ~3, (int(value) & MASK32).to_bytes(4, "little"))


class ArrayValueBridge(GSAUTPUBridge):
    """The GSAU-to-systolic-array bridge, returning the array's results as
    values. The harnesses' bridge packs them as FP16 bit patterns, because
    their vector registers hold raw 16-bit lanes; the scheduler's hold BF16
    values, and the array already rounds its outputs to BF16."""

    def _pack_rsp(self, out_row, meta):
        vec = [0.0] * self.vc.vector_len
        for i, val in enumerate(out_row[: self.size]):
            vec[i] = float(val)
        return {"vdata": vec, "meta": dict(meta), "dtype": meta.get("dtype")}


@dataclass
class AtallaPlatform:
    """The built platform: its parts, and the clock that runs them.

    tick() advances everything one cycle; run_until_done() ticks until the
    program halts. Build one with build_atalla_platform().
    """
    core: SchedulerCore
    vc: Any                          # VectorCore
    spad: Any                        # Scratchpad
    sa: Any                          # SystolicArrayMEISSA or SystolicArrayTPU
    dram: DRAM
    backends: List[Backend]
    vls_bridges: List[Any]
    sysarr_bridge: GSAUTPUBridge
    ports: Dict[str, Any]
    root: CompositeClocked
    perf: Optional[PerfMonitor] = None
    activity: Optional[ActivityProbe] = None
    #: The dependency checker (atalla/check.py), with check=True.
    check: Optional[DependencyChecker] = None
    #: The per-packet profile (atalla/profile.py), with profile=True.
    profile: Optional[Profiler] = None
    #: The execution trace writer (atalla/trace.py), with trace=True.
    tracer: Optional[TraceWriter] = None
    #: The SDMA start/end log (atalla/sdma_log.py), with sdma_log=True.
    sdma_log: Optional[SdmaLog] = None
    #: Names a pc for messages, e.g. "main_block3+20" (ElfProgram.describe).
    describe_pc: Optional[Callable[[int], str]] = None
    #: The DRAM model the masters or the AXI bus send to, when there is one.
    dram_channel: Any = None
    #: The AXI bus (memory/axi.py), when the masters use one.
    axi: Optional[AXIBus] = None
    cycle: int = 0

    def tick(self) -> None:
        self.root.tick(float(self.cycle))
        self.cycle += 1

    def run_until_done(self, limit: int = 1_000_000, hang_after: Optional[int] = HANG_AFTER) -> int:
        """Tick until the program halts and drains; return the cycles taken.

        Raises RuntimeError after `limit` cycles, and SimulationHang (a
        RuntimeError) as soon as nothing in the machine has moved for
        `hang_after` cycles (None: never); both carry atalla/hang.py's report
        of what each part is waiting on."""
        start = self.cycle
        check_at, last_sig, last_change = start + CHECK_EVERY, None, start
        while not self.core.done:
            if self.cycle - start >= limit:
                pc = self.core.pc
                where = "%#x" % pc
                if self.describe_pc is not None and self.describe_pc(pc) != where:
                    where += ", %s" % self.describe_pc(pc)
                raise RuntimeError("no halt after %d cycles (pc %s)\n%s"
                                   % (limit, where, diagnose(self)))
            if self.cycle >= check_at:
                check_at += CHECK_EVERY
                sig = progress_signature(self)
                if sig != last_sig:
                    last_sig, last_change = sig, self.cycle
                elif hang_after is not None and self.cycle - last_change >= hang_after:
                    raise SimulationHang("hung: nothing moved for %d cycles\n%s"
                                         % (self.cycle - last_change,
                                            diagnose(self, self.cycle - last_change)))
            self.tick()
        return self.cycle - start


def build_atalla_platform(program: Dict[int, int], data: Optional[Dict[int, int]] = None, *,
                          systolic_array: str = "meissa", lane_count: int = 16,
                          dram_latency: int = 6, burst_bytes: int = DRAM_BURST_BYTES,
                          warm_icache: bool = False, perf: bool = False,
                          perf_timeline: bool = False, activity: bool = False,
                          check: bool = False, profile: bool = False, trace: bool = False,
                          sdma_log: bool = False,
                          init_sregs: Optional[Dict[int, int]] = None,
                          describe_pc: Optional[Callable[[int], str]] = None,
                          dram_channel: Any = None,
                          axi: Optional[bool] = None,
                          axi_params: Optional[AXIParams] = None,
                          memory_ports: Optional[CoreMemoryPorts] = None,
                          **core_kw) -> AtallaPlatform:
    """`program` and `data` as load_program_text returns them; `data` words
    go into DRAM. `systolic_array` is "meissa" (the RTL's) or "tpu"; extra
    keywords go to SchedulerCore (`history=True` keeps its per-packet
    lists). Nothing that records is attached unless asked for, so a plain
    run pays only for the model. `perf` attaches a PerfMonitor
    (atalla/perf_monitor.py) as platform.perf; `perf_timeline` makes it keep
    the per-cycle timeline too (and implies `perf`). `activity` attaches an ActivityProbe
    (atalla/activity.py) as platform.activity, which records every block's
    state each cycle for tools/activity_view.py. `check` attaches a
    DependencyChecker (atalla/check.py) as platform.check, which reports
    accesses nothing in the hardware orders. `profile` attaches a Profiler
    (atalla/profile.py) as platform.profile, which charges every cycle to
    the packet responsible (and attaches the monitor it reads). `trace`
    attaches a TraceWriter (atalla/trace.py) as platform.tracer: issue and
    writeback events in the format an RTL trace can be compared with.
    `sdma_log` attaches an SdmaLog (atalla/sdma_log.py) as platform.sdma_log:
    each SDMA's start and end, with its addresses and shape. `init_sregs` presets scalar
    registers, as a loader would (c_entry_sregs for compiled C).
    `describe_pc` names a pc in error messages (ElfProgram.describe).
    `dram_channel` (a RamulatorDRAM) times DRAM instead of `dram_latency`.
    `axi` puts the AXI bus between the masters and DRAM (`axi_params` sizes
    it); by default there is one exactly when `dram_channel` is given. With
    no `dram_channel`, the bus's DRAM answers in `dram_latency` cycles, and
    `burst_bytes` gives way to 8-byte beats. `memory_ports` supplies an external
    hierarchy for all six masters (used by build_multicore_platform). Its
    loader owns initialization; it cannot be combined with data, AXI or a
    private dram_channel. The original single-core path remains the default."""
    if memory_ports is not None and (data or dram_channel is not None or axi):
        raise ValueError("external memory_ports cannot be combined with data, AXI or dram_channel")
    use_axi = (dram_channel is not None) if axi is None else bool(axi)
    parts = build_tpu_platform(dtype="bf16", lane_count=lane_count,
                               systolic_array=systolic_array,
                               backend_dram_latency=dram_latency,
                               backend_dram_burst_bytes=BEAT_BYTES if use_axi else burst_bytes,
                               dram_channel=None if use_axi else dram_channel)
    vc, dram, backends = parts.vc, parts.dram, parts.backends
    for addr, word in (data or {}).items():
        dram.write(int(addr), (int(word) & MASK32).to_bytes(4, "little"))

    bus = None
    word_memory = None
    if memory_ports is not None:
        if len(memory_ports.scratchpads) != len(backends):
            raise ValueError("external memory needs one port for every scratchpad")
        dram = memory_ports.dram
        for backend, port in zip(backends, memory_ports.scratchpads):
            backend.attach_dram(dram)
            backend.shared_burst_channel = None
            backend.memory_port = port
        ports = {"icache": memory_ports.icache, "dcache": memory_ports.dcache}
        word_memory = memory_ports.words
    elif use_axi:
        if dram_channel is None:
            dram_channel = FixedLatencyDRAM(dram_latency)
        bus = AXIBus(dram_channel, axi_params)
        for i, backend in enumerate(backends):
            backend.shared_burst_channel = bus.ports[i]
        # a cache line is one burst
        ports = {name: BusMaster(name, bus.port(name), burst_bytes=64)
                 for name in ("icache", "dcache")}
    else:
        channel = backends[0].shared_burst_channel
        ports = {name: BusMaster(name, channel, dram_latency=dram_latency,
                                 burst_bytes=burst_bytes)
                 for name in ("icache", "dcache")}
    core = SchedulerCore(program, vector_core=vc, backends=backends,
                         memory=word_memory if word_memory is not None else DramWords(dram), icache_port=ports["icache"],
                         dcache_port=ports["dcache"], **core_kw)
    if warm_icache:
        core.warm_icache()
    for r, v in (init_sregs or {}).items():
        core.decode2.srf.storage.write(int(r), int(v) & MASK32)
    sysarr_bridge = ArrayValueBridge(vc, parts.sa)

    # build_tpu_platform's tree, with the scheduler core in the vector core's
    # place: it ticks the vector core's units itself.
    root = CompositeClocked("atalla_platform")
    root.add_child(core, phase=PHASE_CORE)
    for bridge in parts.vls_bridges:
        bridge.on_store_commit = core.vector.vst_committed
        root.add_child(bridge, phase=PHASE_VLS)
    root.add_child(sysarr_bridge, phase=PHASE_SYSARR)
    root.add_child(parts.spad, phase=PHASE_SPAD)
    # sim_ram_rr's order: icache, dcache, scratchpads 0-3.
    root.add_child(RoundRobinBackendTicker([ports["icache"], ports["dcache"], *backends]),
                   phase=PHASE_BACKEND)
    if bus is not None:
        root.add_child(bus, phase=PHASE_AXI)
    if dram_channel is not None:
        root.add_child(dram_channel, phase=PHASE_DRAM)
    plat = AtallaPlatform(core=core, vc=vc, spad=parts.spad, sa=parts.sa, dram=dram,
                          backends=backends, vls_bridges=parts.vls_bridges,
                          sysarr_bridge=sysarr_bridge, ports=ports, root=root,
                          describe_pc=describe_pc, dram_channel=dram_channel, axi=bus)
    if perf or perf_timeline or activity or profile:
        # Last in every cycle: it observes and changes nothing.
        plat.perf = PerfMonitor(plat, timeline=perf_timeline or activity)
        root.add_child(plat.perf, phase=PHASE_HARNESS)
    if activity:
        # After the monitor, whose per-cycle bucket it records.
        plat.activity = ActivityProbe(plat)
        root.add_child(plat.activity, phase=PHASE_HARNESS)
    if profile:
        # After the monitor, whose bucket it charges to a packet.
        plat.profile = Profiler(plat)
        root.add_child(plat.profile, phase=PHASE_HARNESS)
    if trace:
        plat.tracer = TraceWriter(plat)
        root.add_child(plat.tracer, phase=PHASE_HARNESS)
    if sdma_log:
        plat.sdma_log = SdmaLog(plat, describe_pc)
    if check:
        plat.check = DependencyChecker(plat)
        root.add_child(plat.check, phase=PHASE_HARNESS)
    return plat

