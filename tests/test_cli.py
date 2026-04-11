from agent_bench.cli import _auto_output_dir, build_parser


def test_auto_output_dir_uses_reports_directory() -> None:
    path = _auto_output_dir("demo")
    assert path.parts[0] == "reports"
    assert path.name.startswith("demo-")


def test_run_parser_accepts_core_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--adapter",
            "autofix_standalone",
            "--model",
            "claude-haiku",
            "--max-steps",
            "9",
        ]
    )
    assert args.command == "run"
    assert args.adapter == "autofix_standalone"
    assert args.model == "claude-haiku"
    assert args.max_steps == 9
