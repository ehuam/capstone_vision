

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from .host import GPU, HostProfile

@dataclass(frozen=True)
class Requirements:
    cpus: int = 1
    mem_gb: float = 0.0
    gpus: int = 0
    gpu_compute_caps: tuple[str, ...] = field(default_factory=tuple)           # empty tuple means any architecture is fine
    gpu_mem_gb: float = 0.0
    disk_gb: float = 0.0                                                  # free space needed at the work root (DFC scratch); 0-> don't check
    walltime_h: float = 0.0                                               # estimation ; 0 -> don't check / no limit
    platform: str = "linux-x86_64"                      
    tags: frozenset[str] = field(default_factory=frozenset)
    
    def _gpu_ok(self, gpu: GPU) -> bool:
        """
        helper function for readability: check if a single GPU meets the compute capability and memory requirements.
        """
        cap_ok = not self.gpu_compute_caps or gpu.compute_cap in self.gpu_compute_caps
        mem_ok = gpu.mem_gb >= self.gpu_mem_gb
        return cap_ok and mem_ok
    
    def usable_gpus(self, h: HostProfile) -> tuple[GPU,...]:
        """
        GPUs on this host that satisfy the contract;
        dfc_env picks from these
        """
        return tuple(g for g in h.gpus if self._gpu_ok(g))

    def unmet(self, h: HostProfile) -> list[str]:
        why = list()
        if h.platform != self.platform:
            why.append(f"platform {h.platform} != {self.platform}")
        if h.cpus < self.cpus:
            why.append(f"cpus {h.cpus} < {self.cpus}")
        if h.mem_gb is not None and h.mem_gb < self.mem_gb:
            why.append(f"mem {h.mem_gb:.1f} < {self.mem_gb} GB")
            
        usable = len(self.usable_gpus(h))
        if usable < self.gpus:
            why.append(
                f"usable gpus {usable} < {self.gpus} "
                f"(caps {self.gpu_compute_caps or 'any'})"
            )
        left = h.seconds_left()
        if self.walltime_h and left is not None and left < self.walltime_h * 3600:
            why.append(f"{left/3600:.1f} h left < {self.walltime_h} h estimated")
        if self.disk_gb and h.disk_free_gb is not None and h.disk_free_gb < self.disk_gb:
            why.append(f"disk {h.disk_free_gb:.0f} GB free at work < {self.disk_gb} GB needed")
        if missing := self.tags - h.tags:
            why.append(f"missing tags {sorted(missing)}")
        return why
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpu_compute_caps"], d["tags"] = list(self.gpu_compute_caps), sorted(self.tags)
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> Requirements:
        d = dict(d)
        d["gpu_compute_caps"] = tuple(d.get("gpu_compute_caps", ()))
        d["tags"] = frozenset(d.get("tags", ()))
        return cls(**d)
            


