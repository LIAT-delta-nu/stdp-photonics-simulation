import argparse
import numpy as np

from dataclasses import is_dataclass, fields
from pathlib import Path
from typing import get_type_hints, get_args, Self


def cli_config(cls):
    if not is_dataclass(cls):
        raise TypeError("cli_dataclass must decorate a dataclass")

    @classmethod
    def add_cli_args_to_parser(cls, parser: argparse.ArgumentParser):
        def str_to_bool(value):
            if isinstance(value, bool):
                return value
            if value.lower() in ("true", "1", "yes", "y"):
                return True
            if value.lower() in ("false", "0", "no", "f"):
                return False
            raise argparse.ArgumentTypeError("Expected a boolean value")

        hints = get_type_hints(cls)

        for field in fields(cls):
            annotation = hints[field.name]
            # Handle unions, e.g. float | np.ndarray
            args = get_args(annotation)
            types_to_check = args if args else (annotation,)

            if int in types_to_check:
                arg_type = int

            elif float in types_to_check:
                arg_type = float

            elif str in types_to_check:
                arg_type = str

            elif bool in types_to_check:
                arg_type = str_to_bool
            
            elif (
                np.ndarray in types_to_check
                or dict in types_to_check
                or list in types_to_check
            ):
                continue

            parser.add_argument(
                f"--{field.name.replace('_', '-')}",
                type=arg_type,
                default=argparse.SUPPRESS,
                required=False,
            )

    def update_from_cli_args(self, args: argparse.Namespace) -> Self:
        for field in fields(self):
            if hasattr(args, field.name):
                setattr(self, field.name, getattr(args, field.name))
        return self

    cls.add_cli_args_to_parser = add_cli_args_to_parser
    cls.update_from_cli_args = update_from_cli_args

    return cls