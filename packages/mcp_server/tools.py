"""Tool registrations.

Tools 1-3 land in #10, 4-6 in #20 and 7 in #21. `ping` exists from the start so the
registry, the decorator and the transport can be tested end to end before any tool with a
domain dependency is written — a skeleton that cannot be exercised is not a skeleton.
"""

from pydantic import BaseModel, ConfigDict, Field

from .registry import tool


class StrictModel(BaseModel):
    """Every tool input inherits this.

    `extra="forbid"` is the difference between a client learning it sent the wrong field and
    a client silently getting a result that ignored half its request.
    """

    model_config = ConfigDict(extra="forbid")


class PingInput(StrictModel):
    echo: str = Field(default="", max_length=200)


class PingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str
    version: str
    echo: str


@tool(
    "ping",
    description="Liveness check. Returns the server name, version, and any echoed string.",
    timeout_s=5.0,
    input_model=PingInput,
    output_model=PingOutput,
)
async def ping(payload: PingInput) -> PingOutput:
    from .server import SERVER_NAME, SERVER_VERSION

    return PingOutput(server=SERVER_NAME, version=SERVER_VERSION, echo=payload.echo)
