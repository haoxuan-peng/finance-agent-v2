from pathlib import Path
from typing import Any

from model_library.agent import (
    Agent,
    AgentConfig,
    AgentHooks,
    TimeLimit,
    ToolCallRecord,
    TurnLimit,
    TurnResult,
    default_before_query,
    truncate_oldest,
)
from model_library.base import LLM, LLMConfig, RawResponse, TextInput
from model_library.base.input import InputItem, SystemInput
from model_library.exceptions import MaxContextWindowExceededError
from pydantic import BaseModel, Field

from .model_factory import get_model
from .prompt import QUESTION_PROMPT, SYSTEM_PROMPT
from .exceptions import RetryExhaustedError
from .tools import (
    VALID_TOOLS,
    Calculator,
    EDGARSearch,
    ParseHtmlPage,
    RetrieveInformation,
    SubmitFinalResult,
    TavilyWebSearch,
    Tool,
    PriceHistory,
)


class Parameters(BaseModel):
    model_name: str
    max_turns: int | None = 50
    max_time: float | None = None
    tools: list[str] = VALID_TOOLS
    llm_config: LLMConfig
    extra_body: dict[str, Any] = Field(default_factory=dict)


def build_input(question: str) -> list[InputItem]:
    return [
        SystemInput(text=SYSTEM_PROMPT),
        TextInput(text=QUESTION_PROMPT.format(question=question)),
    ]


def create_llm(parameters: Parameters) -> LLM:
    """Create a model with the routing and request options in Parameters."""
    if parameters.extra_body:
        return get_model(
            parameters.model_name,
            parameters.llm_config,
            extra_body=parameters.extra_body,
        )
    return get_model(parameters.model_name, parameters.llm_config)


def get_agent(
    parameters: Parameters,
    llm: LLM | None = None,
    log_dir: Path | None = None,
) -> Agent:
    """Helper method to instantiate an agent with the given parameters"""
    if llm is not None and parameters.extra_body:
        raise ValueError(
            "extra_body cannot be applied to an injected llm; configure the supplied model directly"
        )
    if llm is None:
        llm = create_llm(parameters)

    available_tools: dict[str, type[Tool]] = {
        "web_search": TavilyWebSearch,
        "retrieve_information": RetrieveInformation,
        "parse_html_page": ParseHtmlPage,
        "edgar_search": EDGARSearch,
        "calculator": Calculator,
        "price_history": PriceHistory,
    }

    selected_tools: list[Tool] = []
    for tool_name in parameters.tools:
        if tool_name not in available_tools:
            raise Exception(
                f"Tool {tool_name} not found in tools. Available tools: {available_tools.keys()}"
            )
        tool_cls = available_tools[tool_name]
        if tool_name == "retrieve_information":
            tool_config = parameters.llm_config.model_copy(
                update={"prompt_caching": "off"}
            )
            tool_llm = create_llm(
                parameters.model_copy(update={"llm_config": tool_config})
            )
            selected_tools.append(tool_cls(llm=tool_llm))  # type: ignore[call-arg]
        else:
            selected_tools.append(tool_cls())  # type: ignore[call-arg]

    selected_tools.append(SubmitFinalResult())

    # Agent loop stop behavior:
    #
    # The loop exits when:
    # - submit_final_result tool returns done=True -> break, no final_error
    # - max_turns exceeded (when configured) -> final_error = MaxTurnsExceeded
    # - max_time exceeded (when configured) -> final_error = MaxTimeExceeded
    # - query error re-raised by before_query -> caught by outer except, final_error set
    # - context window exceeded -> truncate prior exchanges if available, otherwise stop
    # - text-only response (no tool calls) -> continues (overridden below, default would stop)
    #
    # Answer extraction (default_determine_answer):
    # - On final_error (max_turns, query error, etc): returns ""
    # - On clean exit: returns done tool output (submit_final_result)
    # - Fallback to LLM text: exists in default but is dead code here, because
    #   _should_stop=False means the only clean exit (no final_error) is the done tool break,
    #   and default_determine_answer finds the done record before reaching the text fallback.

    def _before_query(
        history: list[InputItem], last_error: Exception | None
    ) -> list[InputItem]:
        """Truncate on context window overflow, re-raise all other errors (stops the loop).

        Also injects a nudge to call a tool when the previous turn had no tool calls
        (last item in history is a RawResponse, meaning no ToolResult was appended).
        """
        if isinstance(last_error, MaxContextWindowExceededError):
            # Surface the original error once all prior exchanges have been removed.
            if not any(isinstance(item, RawResponse) for item in history):
                raise last_error
            return truncate_oldest(history)
        if history and isinstance(history[-1], RawResponse):
            history.append(
                TextInput(
                    text=(
                        "Your last response produced no tool call. "
                        "Call `submit_final_result` if you have a final result, "
                        "otherwise continue with the next tool call."
                    )
                )
            )
        return default_before_query(history, last_error)

    def _on_tool_result(record: ToolCallRecord, state: dict) -> None:
        if record.error and record.error.type == "RetryExhaustedError":
            raise RetryExhaustedError(record.error.message)

    def _should_stop(turn_result: TurnResult) -> bool:
        """Never stop on text-only responses.

        The model library default stops on text-only responses (no tool calls), but the finance agent
        should keep looping until the model calls submit_final_result or a configured limit is hit.
        """
        return False

    return Agent(
        llm=llm,
        tools=selected_tools,
        name="finance",
        log_dir=log_dir or Path("logs"),
        config=AgentConfig(
            turn_limit=TurnLimit(max_turns=parameters.max_turns)
            if parameters.max_turns is not None
            else None,
            time_limit=(
                TimeLimit(max_seconds=parameters.max_time, include_retries=True)
                if parameters.max_time is not None
                else None
            ),
        ),
        hooks=AgentHooks(
            before_query=_before_query,
            should_stop=_should_stop,
            on_tool_result=_on_tool_result,
        ),
    )
