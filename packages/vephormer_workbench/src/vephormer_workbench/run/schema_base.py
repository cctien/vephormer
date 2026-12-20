"""The bases a project's config schemas are built from. Torch-free and cheap to import."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class OptionName(StrEnum):
    """A closed option set of a config schema.

    A member is the string a config writes, so string comparison, ``match``
    patterns, registry keys and JSON all see that string; the docstring under
    each member states the object it names, formula first, which the
    reference renders beside the member. ``repr`` is the value, quoted,
    rather than ``<BasisName.MONOMIAL: 'monomial'>``, so an error message
    quoting a field quotes what the config wrote.

    Has no members, which is what lets it be subclassed: an enum with members
    is sealed.
    """

    def __repr__(self) -> str:
        return repr(self.value)


class StrictModel(BaseModel):
    """``extra="forbid"`` turns YAML typos into hard errors; ``frozen=True``
    makes a validated object stay validated.

    The one class here meant to be inherited from. Pydantic can carry the
    config without a base -- a plain mixin holding ``model_config``, or
    ``class Foo(BaseModel, extra="forbid")`` -- but both are opt-in per
    model, so a config added later that forgets one silently goes back to
    accepting typos. Inheriting makes strictness the default instead.

    ``frozen`` keeps a validated object validated: assignment after
    construction would bypass every ``model_validator``. Derive changed
    copies with ``model_copy(update=...)`` — which skips validation — or
    reconstruct through the constructor to revalidate.

    ``use_attribute_docstrings`` makes the docstring under a field its description, so the schema
    carries what the source says of each field, which a reader of the records is shown beside a
    changed field (`commands.config_fields`).

    Abstract by a guard rather than by ``ABC``: pydantic's metaclass composes
    with ``ABCMeta``, but only an unimplemented ``@abstractmethod`` would seal
    the class, a stub charged to every subclass. Constructing any config class
    not marked ``@final`` raises instead, so this base and every base beneath
    it can be subclassed and not instantiated, and a leaf that forgets the
    decorator fails at its first construction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, use_attribute_docstrings=True)

    def model_post_init(self, context: object, /) -> None:
        if not getattr(type(self), "__final__", False):
            raise TypeError(
                f"{type(self).__name__} is not @final, so it is a base for config models "
                "and not a config itself."
            )
