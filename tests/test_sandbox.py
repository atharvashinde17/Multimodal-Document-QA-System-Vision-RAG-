from vision_rag.sandbox import run_python


def test_runs_math_and_prints():
    result = run_python("import math\nprint(round(0.5 * 2 * 5 ** 2, 2), math.sqrt(16))")
    assert result.ok and result.output == "25.0 4.0"


def test_blocks_reading_and_writing_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("password")
    result = run_python(f"print(open({str(secret)!r}).read())")
    assert not result.ok and "not allowed" in result.error
    result = run_python("open('evil.txt', 'w').write('x')")
    assert not result.ok


def test_blocks_shell_commands_and_network():
    for code in ["import os\nos.system('echo hacked')",
                 "import subprocess\nsubprocess.run(['echo', 'x'])",
                 "import socket\nsocket.create_connection(('example.com', 80))",
                 "import shutil\nshutil.rmtree('/')",
                 "__import__('os').remove('x')"]:
        result = run_python(code)
        assert not result.ok, code
        assert "hacked" not in result.output


def test_only_math_modules_can_be_imported():
    assert not run_python("import numpy").ok
    assert run_python("from fractions import Fraction\nprint(Fraction(1, 3) + Fraction(1, 6))").output == "1/2"


def test_infinite_loop_times_out():
    result = run_python("while True:\n    pass", timeout=2)
    assert not result.ok and "TimeoutError" in result.error


def test_reports_errors_for_self_healing():
    result = run_python("print(1 / 0)")
    assert not result.ok and result.error.startswith("ZeroDivisionError")
