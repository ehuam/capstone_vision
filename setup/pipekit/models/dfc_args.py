"""
holds the arguments that are passed to the dfc binary 
"""
from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class DfcParserArgs:
    dfc_bin: Path
    onnx_path: Path
    har_path: Path
    hw_arch: str
    net_name: str = ""                              # DFC network name; prefixes every layer name
    end_node_names: tuple[str, ...] = tuple()
    start_node_names: tuple[str, ...] = tuple()
    net_input_shapes: tuple[str, ...] = tuple()
    auto_accept: bool = False
    
    
    def to_cmd(self) -> tuple[str, ...]:
        cmd: list[str] = [
            str(self.dfc_bin / "hailo"),
            "parser",
            "onnx", str(self.onnx_path),
            "--hw-arch", self.hw_arch,
            "--har-path", str(self.har_path)
        ]
        if self.net_name:
            cmd.extend(["--net-name", self.net_name])
        if self.start_node_names:
            cmd.extend(["--start-node-names", *self.start_node_names])
        if self.end_node_names:
            cmd.extend(["--end-node-names", *self.end_node_names])
        if self.net_input_shapes:
            cmd.extend(["--net-input-shapes", *self.net_input_shapes])
        if self.auto_accept:
            cmd.append("-y")
        return tuple(cmd)