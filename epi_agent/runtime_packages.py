from pydantic import BaseModel, ConfigDict, Field


class RuntimePackage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
