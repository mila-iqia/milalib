import sys
from dataclasses import dataclass

from serieux import CommandLineArguments, TaggedUnion, deserialize

from .monitor.cli import Monitor


@dataclass
class MilaLib:
    """Library of helpers for Mila researchers."""

    # Subcommand to run
    command: TaggedUnion[Monitor]


def main(argv: list[str] | None = None) -> None:
    args = deserialize(MilaLib, CommandLineArguments(sys.argv[1:] if argv is None else argv))
    args.command.run()


if __name__ == "__main__":
    main()
