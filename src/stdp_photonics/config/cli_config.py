import argparse
import numpy as np

from dataclasses import is_dataclass, fields
from pathlib import Path
from typing import get_type_hints, get_args, get_origin, Self, Union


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

        type_hints = get_type_hints(cls)

        for field in fields(cls):
            field_type_hint = type_hints[field.name]

            # If typehint is a Union, split into the Union types
            if get_origin(field_type_hint) == Union:
                field_type_hint = get_args(field_type_hint)

            if not isinstance(field_type_hint, tuple):
                field_type_hint = (field_type_hint,)

            # Check if any of the types is a list / tuple
            # If any if the types is a list/tuple, use that type as the base for cli argument
            # If no field is a list/tuple, use the first type as the base for cli argument

            for t in field_type_hint:
                if get_origin(t) in (list, tuple):
                    nargs = "+"
                    arg_type = get_args(t)[0]
                    break
            else:
                nargs = None
                arg_type = field_type_hint[0]
                
            # Filter datatypes which are not easily parsed from cli (such as ndarray):
            if arg_type not in (int, float, str, bool):
                continue

            # Handle special case: bool needs special parsing function
            if arg_type == bool:
                arg_type = str_to_bool

            parser.add_argument(
                f"--{field.name.replace('_', '-')}",
                type=arg_type,
                default=argparse.SUPPRESS,
                required=False,
                nargs=nargs
            )


    def update_from_cli_args(self, args: argparse.Namespace) -> Self:
        # Argparse returns all sequences as lists. 
        # If necessary, convert to tuple to match type hint
        type_hints = get_type_hints(cls)

        for field in fields(cls):
            if hasattr(args, field.name):

                field_type_hint = type_hints[field.name]

                # If typehint is a Union, split into the Union types
                if get_origin(field_type_hint) == Union:
                    field_type_hint = get_args(field_type_hint)

                if not isinstance(field_type_hint, tuple):
                    field_type_hint = (field_type_hint,)

                # Check if any of the types is a tuple
                # If any if the types is a tuple, convert cli argument to tuple
                # If no field is a tuple, use the cli argument as-is

                cli_argument = getattr(args, field.name)
                if cli_argument is list:
                    for t in field_type_hint:
                        if get_origin(t) is tuple:
                            cli_argument = tuple(cli_argument)
                            break
                setattr(self, field.name, cli_argument)

        return self


    cls.add_cli_args_to_parser = add_cli_args_to_parser
    cls.update_from_cli_args = update_from_cli_args

    return cls