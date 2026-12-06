from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class AuthRequest(_Base):
    username: str = ""
    password: str = ""


class IngestRequest(_Base):
    content: str = Field(default="", validation_alias=AliasChoices("content", "text", "body"))
    source_id: str = Field(
        default="document.txt",
        validation_alias=AliasChoices("sourceId", "source_id", "source"),
    )

    def get_content(self) -> str:
        return (self.content or "").strip()

    def get_source_id(self) -> str:
        return (self.source_id or "").strip() or "document.txt"


class QueryRequest(_Base):
    query: str = Field(default="", validation_alias=AliasChoices("query", "message", "question"))
    conversation_id: str = Field(
        default="",
        validation_alias=AliasChoices("conversationId", "conversation_id", "conversation"),
    )

    def get_query(self) -> str:
        return (self.query or "").strip()

    def get_conversation_id(self) -> str:
        return (self.conversation_id or "").strip()


class ChatRequest(_Base):
    message: str = Field(default="", validation_alias=AliasChoices("message", "query", "question"))
    conversation_id: str = Field(
        default="",
        validation_alias=AliasChoices("conversationId", "conversation_id", "conversation"),
    )

    def get_message(self) -> str:
        return (self.message or "").strip()

    def get_conversation_id(self) -> str:
        return (self.conversation_id or "").strip()
