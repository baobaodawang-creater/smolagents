#!/usr/bin/env python
# coding=utf-8

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import warnings
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from smolagents.utils import sanitize_for_rich


__all__ = [
    "AgentLogger",
    "LogLevel",
    "Monitor",
    "TokenUsage",
    "Timing",
    "CostUsage",
    "CostSummary",
    "CostTracker",
    "MODEL_PRICING",
    "calculate_cost",
]


MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-2024-05-13": {"input": 5.00, "output": 15.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o-mini-2024-07-18": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet-20240620": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-opus-4": {"input": 15.00, "output": 75.00},
    "claude-3-opus": {"input": 15.00, "output": 75.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "claude-3-7-sonnet": {"input": 3.00, "output": 15.00},
}


def _normalize_model_id(model_id: str) -> str:
    """Normalize model ID to match against pricing keys."""
    model_id_lower = model_id.lower()
    
    for prefix in ["openai/", "anthropic/", "bedrock/", "azure/", "gcp/"]:
        if model_id_lower.startswith(prefix):
            model_id_lower = model_id_lower[len(prefix):]
            break
    
    known_patterns = [
        ("gpt-4o-mini", ["gpt-4o-mini"]),
        ("gpt-4o", ["gpt-4o"]),
        ("gpt-4-turbo", ["gpt-4-turbo"]),
        ("gpt-4", ["gpt-4"]),
        ("gpt-3.5-turbo", ["gpt-3.5-turbo"]),
        ("claude-3-7-sonnet", ["claude-3-7-sonnet"]),
        ("claude-3-5-sonnet", ["claude-3-5-sonnet"]),
        ("claude-sonnet-4", ["claude-3-sonnet"]),
        ("claude-3-opus", ["claude-3-opus", "claude-opus-4"]),
        ("claude-3-haiku", ["claude-3-haiku"]),
    ]
    
    for normalized_key, patterns in known_patterns:
        for pattern in patterns:
            if pattern in model_id_lower:
                return normalized_key
    
    if model_id_lower in MODEL_PRICING:
        return model_id_lower
    
    return model_id_lower


def calculate_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    pricing: dict[str, dict[str, float]] | None = None,
) -> float:
    """
    Calculate the cost in USD for a model call.
    
    Args:
        model_id: The model identifier.
        input_tokens: Number of input/prompt tokens.
        output_tokens: Number of output/completion tokens.
        pricing: Optional custom pricing dictionary. If None, uses default MODEL_PRICING.
    
    Returns:
        The estimated cost in USD. If the model is not found in pricing, returns 0.0
        and issues a warning.
    """
    if pricing is None:
        pricing = MODEL_PRICING
    
    normalized_model_id = _normalize_model_id(model_id)
    
    if normalized_model_id not in pricing:
        warnings.warn(
            f"Model '{model_id}' not found in pricing table. Cost will be recorded as $0.00.",
            UserWarning,
        )
        return 0.0
    
    model_pricing = pricing[normalized_model_id]
    
    input_key = "input" if "input" in model_pricing else "input_per_million"
    output_key = "output" if "output" in model_pricing else "output_per_million"
    
    input_cost = (input_tokens / 1_000_000) * model_pricing[input_key]
    output_cost = (output_tokens / 1_000_000) * model_pricing[output_key]
    
    return input_cost + output_cost


@dataclass
class CostUsage:
    """
    Contains the cost information for a given step or run.
    """

    input_tokens: int
    output_tokens: int
    cost_usd: float
    model_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def dict(self):
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "model_id": self.model_id,
        }


@dataclass
class CostSummary:
    """
    Contains a summary of cost and token usage for an agent run.
    
    This dataclass provides a structured view of the total tokens used
    and estimated costs incurred during an agent's execution.
    """

    model_id: str | None
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float
    call_count: int

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to dictionary format for backward compatibility.
        
        Returns:
            A dictionary containing all the summary fields.
        """
        return {
            "model_id": self.model_id,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "call_count": self.call_count,
        }

    def __getitem__(self, key: str) -> Any:
        """
        Support dict-like access for backward compatibility.
        
        This allows old code that used `cost_summary["total_tokens"]` to continue working.
        """
        return getattr(self, key)

    def __contains__(self, key: object) -> bool:
        """
        Support 'in' operator for backward compatibility.
        
        This allows old code that used `"model_id" in cost_summary` to continue working.
        """
        if not isinstance(key, str):
            return False
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Support dict-like get() for backward compatibility.
        """
        return getattr(self, key, default)

    def copy(self) -> dict[str, Any]:
        """
        Support dict-like copy() for backward compatibility.
        
        Returns a shallow copy of the dictionary representation.
        """
        return self.to_dict().copy()

    def keys(self):
        """
        Support dict-like keys() for backward compatibility.
        """
        return self.to_dict().keys()

    def values(self):
        """
        Support dict-like values() for backward compatibility.
        """
        return self.to_dict().values()

    def items(self):
        """
        Support dict-like items() for backward compatibility.
        """
        return self.to_dict().items()


class CostTracker:
    """
    Tracks token usage and estimated USD costs for model calls.
    
    This class keeps a running total of tokens used and costs incurred
    across multiple model calls. It supports both custom pricing and
    uses built-in pricing for common models as defaults.
    
    Args:
        model_id: The default model ID to use for cost calculation.
        pricing: Optional custom pricing dictionary to override or
            extend the default MODEL_PRICING. The format should be:
            `{"model_name": {"input": float, "output": float}}`
            where values are in USD per million tokens.
    """

    def __init__(
        self,
        model_id: str | None = None,
        pricing: dict[str, dict[str, float]] | None = None,
    ):
        self.model_id = model_id
        self._pricing = pricing or {}
        
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0
        self._total_cost_usd: float = 0.0
        self._calls: list[CostUsage] = []
        self._warned_models: set[str] = set()

    def _get_pricing(self) -> dict[str, dict[str, float]]:
        """Get the combined pricing dictionary."""
        if self._pricing:
            return {**MODEL_PRICING, **self._pricing}
        return MODEL_PRICING

    def track_call(
        self,
        input_tokens: int,
        output_tokens: int,
        model_id: str | None = None,
    ) -> CostUsage:
        """
        Track a single model call's token usage and cost.
        
        Args:
            input_tokens: Number of input/prompt tokens used.
            output_tokens: Number of output/completion tokens used.
            model_id: Optional model ID to use for this call (overrides default).
            
        Returns:
            A CostUsage dataclass with the details of this call.
        """
        actual_model_id = model_id or self.model_id
        
        if actual_model_id is None:
            warnings.warn(
                "No model_id provided for cost tracking. "
                "Cost will be recorded as 0. "
                "Please provide a model_id to enable cost calculation.",
                UserWarning,
            )
            cost_usd = 0.0
        else:
            normalized_model = _normalize_model_id(actual_model_id)
            pricing = self._get_pricing()
            
            if normalized_model not in pricing and actual_model_id not in self._warned_models:
                self._warned_models.add(actual_model_id)
            
            cost_usd = calculate_cost(
                actual_model_id,
                input_tokens,
                output_tokens,
                pricing=pricing,
            )
        
        usage = CostUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            model_id=actual_model_id,
        )
        
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._total_cost_usd += cost_usd
        self._calls.append(usage)
        
        return usage

    @property
    def total_input_tokens(self) -> int:
        """Total input/prompt tokens across all tracked calls."""
        return self._total_input_tokens

    @property
    def total_output_tokens(self) -> int:
        """Total output/completion tokens across all tracked calls."""
        return self._total_output_tokens

    @property
    def total_tokens(self) -> int:
        """Total tokens (input + output) across all tracked calls."""
        return self._total_input_tokens + self._total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        """Total estimated USD cost across all tracked calls."""
        return self._total_cost_usd

    @property
    def call_count(self) -> int:
        """Number of tracked calls."""
        return len(self._calls)

    @property
    def calls(self) -> list[CostUsage]:
        """List of CostUsage for each tracked call."""
        return list(self._calls)

    @property
    def step_usages(self) -> list[CostUsage]:
        """List of CostUsage for each tracked call (alias for calls)."""
        return self._calls

    def get_summary(self) -> dict[str, Any]:
        """
        Get a summary of all tracked usage and costs.
        
        Returns:
            A dictionary with total counts.
        """
        return {
            "model_id": self.model_id,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self._total_cost_usd,
            "call_count": len(self._calls),
        }

    def get_cost_summary(self) -> CostSummary:
        """
        Get a CostSummary dataclass of all tracked usage and costs.
        
        Returns:
            A CostSummary dataclass with total counts.
        """
        return CostSummary(
            model_id=self.model_id,
            total_input_tokens=self._total_input_tokens,
            total_output_tokens=self._total_output_tokens,
            total_tokens=self.total_tokens,
            total_cost_usd=self._total_cost_usd,
            call_count=len(self._calls),
        )

    def reset(self) -> None:
        """Reset all tracked counters and history."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost_usd = 0.0
        self._calls = []
        self._warned_models = set()


@dataclass
class TokenUsage:
    """
    Contains the token usage information for a given step or run.
    """

    input_tokens: int
    output_tokens: int
    total_tokens: int = field(init=False)

    def __post_init__(self):
        self.total_tokens = self.input_tokens + self.output_tokens

    def dict(self):
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class Timing:
    """
    Contains the timing information for a given step or run.
    """

    start_time: float
    end_time: float | None = None

    @property
    def duration(self):
        return None if self.end_time is None else self.end_time - self.start_time

    def dict(self):
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
        }

    def __repr__(self) -> str:
        return f"Timing(start_time={self.start_time}, end_time={self.end_time}, duration={self.duration})"


class Monitor:
    def __init__(self, tracked_model, logger):
        self.step_durations = []
        self.tracked_model = tracked_model
        self.logger = logger
        self.total_input_token_count = 0
        self.total_output_token_count = 0

    def get_total_token_counts(self) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.total_input_token_count,
            output_tokens=self.total_output_token_count,
        )

    def reset(self):
        self.step_durations = []
        self.total_input_token_count = 0
        self.total_output_token_count = 0

    def update_metrics(self, step_log):
        """Update the metrics of the monitor.

        Args:
            step_log ([`MemoryStep`]): Step log to update the monitor with.
        """
        step_duration = step_log.timing.duration
        self.step_durations.append(step_duration)
        console_outputs = f"[Step {len(self.step_durations)}: Duration {step_duration:.2f} seconds"

        if step_log.token_usage is not None:
            self.total_input_token_count += step_log.token_usage.input_tokens
            self.total_output_token_count += step_log.token_usage.output_tokens
            console_outputs += (
                f"| Input tokens: {self.total_input_token_count:,} | Output tokens: {self.total_output_token_count:,}"
            )
        console_outputs += "]"
        self.logger.log(Text(console_outputs, style="dim"), level=1)


class LogLevel(IntEnum):
    OFF = -1  # No output
    ERROR = 0  # Only errors
    INFO = 1  # Normal output (default)
    DEBUG = 2  # Detailed output


YELLOW_HEX = "#d4b702"


class AgentLogger:
    def __init__(self, level: LogLevel = LogLevel.INFO, console: Console | None = None):
        self.level = level
        if console is None:
            self.console = Console(highlight=False)
        else:
            self.console = console

    def log(self, *args, level: int | str | LogLevel = LogLevel.INFO, **kwargs) -> None:
        """Logs a message to the console.

        Args:
            level (LogLevel, optional): Defaults to LogLevel.INFO.
        """
        if isinstance(level, str):
            level = LogLevel[level.upper()]
        if level <= self.level:
            self.console.print(*args, **kwargs)

    def log_error(self, error_message: str) -> None:
        self.log(Text(sanitize_for_rich(error_message), style="bold red"), level=LogLevel.ERROR)

    def log_markdown(self, content: str, title: str | None = None, level=LogLevel.INFO, style=YELLOW_HEX) -> None:
        markdown_content = Syntax(
            content,
            lexer="markdown",
            theme="github-dark",
            word_wrap=True,
        )
        if title:
            self.log(
                Group(
                    Rule(
                        "[bold italic]" + title,
                        align="left",
                        style=style,
                    ),
                    markdown_content,
                ),
                level=level,
            )
        else:
            self.log(markdown_content, level=level)

    def log_code(self, title: str, content: str, level: int = LogLevel.INFO) -> None:
        self.log(
            Panel(
                Syntax(
                    content,
                    lexer="python",
                    theme="monokai",
                    word_wrap=True,
                ),
                title="[bold]" + title,
                title_align="left",
                box=box.HORIZONTALS,
            ),
            level=level,
        )

    def log_rule(self, title: str, level: int = LogLevel.INFO) -> None:
        self.log(
            Rule(
                "[bold white]" + title,
                characters="━",
                style=YELLOW_HEX,
            ),
            level=LogLevel.INFO,
        )

    def log_task(self, content: str, subtitle: str, title: str | None = None, level: LogLevel = LogLevel.INFO) -> None:
        # Important: `content` can contain arbitrary tool logs / payloads. If we embed it
        # inside Rich markup (e.g. f"[bold]{content}"), any stray "[/...]" sequences or
        # binary-ish characters can crash Rich's markup parser. Render the content as
        # `Text` instead, and apply styling via Text/style, not markup.
        safe_content = sanitize_for_rich(content)
        safe_subtitle = sanitize_for_rich(subtitle)
        content_text = Text("\n") + Text(safe_content, style="bold") + Text("\n")
        subtitle_text = Text(safe_subtitle)
        self.log(
            Panel(
                content_text,
                title="[bold]New run" + (f" - {title}" if title else ""),
                subtitle=subtitle_text,
                border_style=YELLOW_HEX,
                subtitle_align="left",
            ),
            level=level,
        )

    def log_messages(self, messages: list[dict], level: LogLevel = LogLevel.DEBUG) -> None:
        messages_as_string = "\n".join([json.dumps(message.dict(), indent=4) for message in messages])
        self.log(
            Syntax(
                messages_as_string,
                lexer="markdown",
                theme="github-dark",
                word_wrap=True,
            ),
            level=level,
        )

    def visualize_agent_tree(self, agent):
        def create_tools_section(tools_dict):
            table = Table(show_header=True, header_style="bold")
            table.add_column("Name", style="#1E90FF")
            table.add_column("Description")
            table.add_column("Arguments")

            for name, tool in tools_dict.items():
                args = [
                    f"{arg_name} (`{info.get('type', 'Any')}`{', optional' if info.get('optional') else ''}): {info.get('description', '')}"
                    for arg_name, info in getattr(tool, "inputs", {}).items()
                ]
                table.add_row(name, getattr(tool, "description", str(tool)), "\n".join(args))

            return Group("🛠️ [italic #1E90FF]Tools:[/italic #1E90FF]", table)

        def get_agent_headline(agent, name: str | None = None):
            name_headline = f"{name} | " if name else ""
            return f"[bold {YELLOW_HEX}]{name_headline}{agent.__class__.__name__} | {agent.model.model_id}"

        def build_agent_tree(parent_tree, agent_obj):
            """Recursively builds the agent tree."""
            parent_tree.add(create_tools_section(agent_obj.tools))

            if agent_obj.managed_agents:
                agents_branch = parent_tree.add("🤖 [italic #1E90FF]Managed agents:")
                for name, managed_agent in agent_obj.managed_agents.items():
                    agent_tree = agents_branch.add(get_agent_headline(managed_agent, name))
                    if managed_agent.__class__.__name__ == "CodeAgent":
                        agent_tree.add(
                            f"✅ [italic #1E90FF]Authorized imports:[/italic #1E90FF] {managed_agent.additional_authorized_imports}"
                        )
                    agent_tree.add(f"📝 [italic #1E90FF]Description:[/italic #1E90FF] {managed_agent.description}")
                    build_agent_tree(agent_tree, managed_agent)

        main_tree = Tree(get_agent_headline(agent))
        if agent.__class__.__name__ == "CodeAgent":
            main_tree.add(
                f"✅ [italic #1E90FF]Authorized imports:[/italic #1E90FF] {agent.additional_authorized_imports}"
            )
        build_agent_tree(main_tree, agent)
        self.console.print(main_tree)
