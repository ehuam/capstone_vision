"""
Ledger.reset with keys: only the named contracts go back to pending; a missing key or a key in
the wrong status is an error and resets nothing. Without keys, the old behaviour (all in status).
Run from setup/:  python tests/test_ledger_reset.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipekit.core.cli import main as cli_main                          # noqa: E402
from pipekit.core.ledger import Ledger                                 # noqa: E402
from pipekit.models.contract import Contract, HostInfo, Status         # noqa: E402


def contract(i: int) -> Contract:
    return Contract("test", ("a",), {"i": i}, f"c{i}")


def status(ledger: Ledger) -> dict:
    return {r.contract.label: r.status for r in ledger.records().values()}


def main():
    with tempfile.TemporaryDirectory() as t:
        led = Ledger(Path(t) / "ledger.json")
        c1, c2, c3 = contract(1), contract(2), contract(3)
        assert led.add([c1, c2, c3]) == (3, 0)
        host = HostInfo.current()
        for c, ok in ((c1, False), (c2, False), (c3, True)):        # claim order = insertion order
            rec = led.claim(host)
            assert rec.contract.key == c.key, (rec.contract.label, c.label)
            assert (led.complete if ok else lambda k, a: led.fail(k, a, "a", "boom"))(c.key, rec.attempts)
        assert status(led) == {"c1": Status.FAILED, "c2": Status.FAILED, "c3": Status.DONE}

        assert led.reset([Status.FAILED], [c1.key]) == 1
        assert status(led) == {"c1": Status.PENDING, "c2": Status.FAILED, "c3": Status.DONE}
        print("key ok: one of two failed contracts reset, the other untouched")

        for keys, why in (([c2.key, "0" * 16], "missing"), ([c3.key], "done"), ([c1.key], "pending")):
            before = status(led)
            try:
                led.reset([Status.FAILED], keys)
                raise AssertionError(f"reset accepted {keys}")
            except ValueError as e:
                assert why in str(e), e
            assert status(led) == before, "a refused reset changed the ledger"
        print("refusals ok: missing key, done contract, pending contract; nothing reset in each case")

        assert led.reset([Status.DONE], [c3.key]) == 1                # explicit status: a done one can be redone
        assert status(led)["c3"] is Status.PENDING
        assert led.reset([Status.FAILED]) == 1                        # no keys: every failed one (c2)
        assert status(led) == {"c1": Status.PENDING, "c2": Status.PENDING, "c3": Status.PENDING}
        print("status ok: --status done with a key; no keys resets all in status (as before)")

        led2 = Ledger(Path(t) / "l2.json")
        led2.add([c1, c2])
        for c in (c1, c2):
            rec = led2.claim(host)
            led2.fail(c.key, rec.attempts, "a", "boom")
        assert cli_main(["reset", "--ledger", str(led2.path), "--key", c2.key]) == 0
        assert status(led2) == {"c1": Status.FAILED, "c2": Status.PENDING}
        print("cli ok: pipekit reset --key")
    print("all passed")


if __name__ == "__main__":
    main()
