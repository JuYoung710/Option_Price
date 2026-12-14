"""예제 스크립트와 수렴 그림 생성 코드가 정상 실행되는지 확인한다."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_compare_script_prints_the_three_prices():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "compare.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output = completed.stdout
    assert "Black-Scholes" in output
    assert "QuantLib" in output
    assert "Monte Carlo" in output
    assert "Crank-Nicolson" in output
    assert "10.45058357" in output
    assert "5.57352602" in output
    assert "inside 95% CI" in output


def test_convergence_script_writes_a_png(tmp_path: Path):
    output = tmp_path / "mc_convergence.png"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "plot_convergence.py"),
            "--output",
            str(output),
            "--seeds",
            "8",
            "--min-power",
            "10",
            "--max-power",
            "15",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.is_file()
    assert output.read_bytes().startswith(b"\x89PNG")
    assert "slope=" in completed.stdout