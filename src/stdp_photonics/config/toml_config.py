import tomllib
import tomli_w
from pathlib import Path
from dataclasses import fields
from typing import Self


def toml_config(section: str | None = None):
    def decorator(cls):
        cls._toml_section = section

        @classmethod
        def from_toml(
            cls,
            path: str | Path,
            section: str | None = None,
            case: str | None = None,
        ) -> Self:

            if section is None:
                section = cls._toml_section

            with open(path, "rb") as f:
                data = tomllib.load(f)

            if case is not None:
                data = data[case]

            if section is not None:
                subsections = section.replace(" ","").split(".")
                for subsection in subsections:
                    data = data[subsection]

            return cls(**data)

        def update_from_toml(
            self, 
            path: str | Path, 
            section: str | None = None,
            case: str | None = None,
        ) -> Self:
            
            if section is None:
                section = cls._toml_section

            with open(path, "rb") as f:
                data = tomllib.load(f)

            if case is not None:
                data = data[case]

            if section is not None:
                subsections = section.replace(" ","").split(".")
                for subsection in subsections:
                    if subsection in data:
                        data = data[subsection]
                    else: # If the specified section is missing from toml, skip the update
                        return self

            for key, value in data.items():
                if key in self.__dataclass_fields__:
                    setattr(self, key, value)

            return self

        def to_toml(self, path: str | Path, section: str | None=None, case: str="case"):

            if section is None:
                section = cls._toml_section

            path = Path(path)
            if path.exists():
                with path.open("rb") as field:
                    data = tomllib.load(field)
            else:
                data = {}

            case_table = data.setdefault(case, {})
            subsections = section.replace(" ","").split(".")
            section_table = case_table.setdefault(subsections[0], {})
            # Handle the case where the section argument has subsections, separated by dots.
            for subsection in subsections[1:]:
                section_table = section_table.setdefault(subsection, {})

            for field in fields(self):
                if isinstance(getattr(self, field.name), (int, float, str, bool, list, tuple, dict)):
                    section_table[field.name]= getattr(self, field.name)

            with open(path, "wb") as f:
                tomli_w.dump(data, f)

        cls.update_from_toml = update_from_toml
        cls.from_toml = from_toml
        cls.to_toml = to_toml
        return cls

    return decorator

def load_toml_config_as_dict(
    path: str | Path,
) -> Self:
    with open(path, "rb") as f:
        data : dict = tomllib.load(f)
    return data