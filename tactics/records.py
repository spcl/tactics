# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The record every Tactics answer is: a frozen pydantic model, and the outcome enums its ``status`` takes."""

import enum
from typing import Self

from pydantic import BaseModel, ConfigDict


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


class Name(enum.StrEnum):
    """A string enum that reads as its string in a message's ``repr`` too."""

    def __repr__(self) -> str:
        return repr(self.value)


class MoveStatus(Name):
    """What a labeled call did. Only ``APPLIED`` changed the program."""

    APPLIED = "applied"
    ILLEGAL = "illegal"
    NOT_FOUND = "not-found"


class KernelStatus(Name):
    """What a kernel source did. ``OK`` matched the oracle and ``UNCHECKED`` had no oracle to match: only these two
    changed the kernel's library."""

    OK = "ok"
    UNCHECKED = "unchecked"
    REFUSED = "refused"
    BUILD_FAILED = "build-failed"
    WRONG = "wrong"


class Refusal(Name):
    """Why a labeled call changed nothing, as a class the plugin record counts. The text says the rest."""

    #: No row holds the label, or a change retired it.
    UNKNOWN_LABEL = "unknown-label"
    #: The rows are not of the kinds, or not in the places, the move takes.
    WRONG_ROW_KIND = "wrong-row-kind"
    #: The run switched the move or its category off.
    CATEGORY_OFF = "category-off"
    #: DaCe's legality check, or its dependence analysis, said no.
    DEPENDENCE = "dependence"
    #: A crossed block touches what the row reads or writes.
    EFFECTS = "effects"
    #: A rule or an invariant of communicating programs.
    COMMUNICATION = "communication"
    #: A bad tile size, cap, implementation, value, layout or scope.
    ARGUMENT = "argument"
    #: Not classified. The test suite refuses none of these.
    OTHER = "other"


class Refused(str):
    """A refusal's text with its class: a ``str``, so every caller of a planner's ``Rewrite | str`` reads the text."""

    refusal: Refusal

    def __new__(cls, text: str, refusal: Refusal) -> Self:
        made = super().__new__(cls, text)
        made.refusal = refusal
        return made

    def __reduce__(self) -> tuple[type[Self], tuple[str, Refusal]]:  # pickling passes the class too
        return type(self), (str(self), self.refusal)


class UnclassedRefusal(UserWarning):
    """A refusal of class :attr:`Refusal.OTHER`. The test suite turns it into an error, so every refusal a test meets
    carries its class."""


def refusal_of(reason: str) -> Refusal:
    """The class of ``reason``: its own for a :class:`Refused`, else :attr:`Refusal.OTHER`."""
    return reason.refusal if isinstance(reason, Refused) else Refusal.OTHER


#: What a failing transformation, build or run may raise without ending the session: a library's ``sys.exit`` too.
CRASHES = (Exception, SystemExit)
