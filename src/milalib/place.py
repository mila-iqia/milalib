import platform
import re
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from serieux import JSON, Sources, deserialize

from .utils import Runner


@dataclass
class Place:
    name: str = None
    remote: str = None
    host: re.Pattern = None
    computer_name: str = None
    runner_defaults: JSON = field(default_factory=dict)

    def __post_init__(self):
        if self.name is None:
            self.name = self.remote
        elif self.remote is None:
            self.remote = self.name
        if isinstance(self.host, str):
            self.host = re.compile(self.host)

    def is_here(self):
        if self.computer_name and platform.system() == "Darwin":
            result = subprocess.run(
                ["scutil", "--get", "ComputerName"], capture_output=True, text=True, check=False
            )
            return result.stdout.strip() == self.computer_name
        elif self.host:
            return bool(self.host.fullmatch(socket.gethostname()))
        else:
            return False

    def make_runner(self, **kwargs):
        return deserialize(Runner, Sources(self.runner_defaults, kwargs))


@dataclass
class PlaceDirectory:
    places: dict[str, Place] = field(default_factory=dict)

    def __post_init__(self):
        for name, place in self.places.items():
            if place.name is None:
                place.name = name

    def here(self) -> Place:
        for place in self.places.values():
            if place.is_here():
                return place
        raise Exception("No defined Place corresponds to here")  # noqa


directory = deserialize(PlaceDirectory, Path(__file__).parent / "directory.json")
