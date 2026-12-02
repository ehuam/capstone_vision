"""
Contract.tag: the experiment name from the optimize YAML (overrides: tag:). Information only:
it must not change the contract key, and ledgers written before it existed must still load.
Run from setup/:  python tests/test_contract_tag.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.models.contract import Contract   # noqa: E402


def main():
    base = Contract("optimize", ("a", "b"), {"model_name": "m", "opt_level": 1}, "m_L1_r0")
    tagged = Contract("optimize", ("a", "b"), {"model_name": "m", "opt_level": 1}, "m_L1_r0", tag="E2 dw16")
    renamed = Contract("optimize", ("a", "b"), {"model_name": "m", "opt_level": 1}, "m_L1_r0", tag="E2 other")
    assert base.key == tagged.key == renamed.key, "tag changed the contract key"
    print(f"key ok: {base.key} with and without a tag")

    d = json.loads(json.dumps(tagged.to_dict()))
    assert d["tag"] == "E2 dw16" and Contract.from_dict(d) == tagged
    old = {k: v for k, v in base.to_dict().items() if k != "tag"}       # a ledger entry from before tags
    assert Contract.from_dict(old).tag == "" and Contract.from_dict(old).key == base.key
    print("ledger ok: tag round-trips; entries without a tag load with tag ''")
    print("all passed")


if __name__ == "__main__":
    main()
