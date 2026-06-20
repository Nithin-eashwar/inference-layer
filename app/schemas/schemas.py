from pydantic import BaseModel, Field
from decimal import Decimal

class ChatMessage(BaseModel):
    role: str = Field(..., description="The role of the message sender (e.g., 'user', 'assistant').")
    content: str = Field(..., description="The content of the message.")

class ChatRequest(BaseModel):
    model: str | None = Field(
        default="auto",
        description="Model name to use. Use 'auto' (or omit) to enable heuristic routing.",
    )
    messages: list[ChatMessage] = Field(..., description="A list of messages in the chat history.")
    max_tokens: int = Field(1000, description="The maximum number of tokens to generate in the response.")
    temperature: float = Field(0.7, description="The sampling temperature to use for generating responses.")

class ChatResponse(BaseModel):
    response: str = Field(..., description="The generated response from the model.")
    input_token: int = Field(..., description="The number of tokens used in the input.")
    output_token: int = Field(..., description="The number of tokens used in the output.")
    model: str = Field(..., description="The name of the model used for the chat.")
    fallback_model: str | None = Field(default=None, description="The name of the fallback model used, if the primary model was unavailable.")
    transaction_cost: Decimal = Field(..., description="The cost of the transaction.")
    remaining_credits: Decimal = Field(..., description="The remaining credits for the user.")
    complexity_score: float = Field(..., description="The computed complexity score for the request, used for auto-routing.")
    pii_redacted: bool = Field(default=False, description="Whether PII was redacted from the prompt or response.")
    guardrail_violations: list[str] = Field(default_factory=list, description="List of guardrail violation types detected.")