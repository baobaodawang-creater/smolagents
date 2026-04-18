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
import math
import re
from dataclasses import dataclass, field
from typing import Any

from .monitoring import TokenUsage


__all__ = ["DEFAULT_PRICING", "ModelUsage", "UsageSummary", "UsageTracker", "estimate_tokens"]


DEFAULT_PRICING = {
    "gpt-4o": {"input": 2.50 / 1000000, "output": 10.00 / 1000000},
    "gpt-4o-mini": {"input": 0.15 / 1000000, "output": 0.60 / 1000000},
    "claude-3-5-sonnet": {"input": 3.00 / 1000000, "output": 15.00 / 1000000},
    "deepseek-chat": {"input": 0.20 / 1000000, "output": 0.60 / 1000000},
}


@dataclass
class ModelUsage:
    model_id: str
    input_tokens: int = 0
    output_tokens: int = 0
    call_count: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageSummary:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    call_count: int
    total_cost: float
    per_model: dict[str, ModelUsage]

    def dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "call_count": self.call_count,
            "total_cost": self.total_cost,
            "per_model": {
                model_id: {
                    "input_tokens": m.input_tokens,
                    "output_tokens": m.output_tokens,
                    "total_tokens": m.total_tokens,
                    "call_count": m.call_count,
                }
                for model_id, m in self.per_model.items()
            },
        }


def estimate_tokens(text: str | None) -> int:
    if text is None:
        return 0

    text = str(text)

    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))

    remaining_text = re.sub(r"[\u4e00-\u9fff]", "", text)

    words = re.findall(r"\w+|[^\w\s]", remaining_text, re.UNICODE)
    word_count = len(words)

    estimated_tokens = math.ceil(chinese_chars * 0.7 + word_count * 0.75)

    return max(estimated_tokens, 1)


def extract_token_usage_from_response(response: Any) -> TokenUsage | None:
    if response is None:
        return None

    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    input_tokens = getattr(usage, "prompt_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "input_tokens", None)

    output_tokens = getattr(usage, "completion_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "output_tokens", None)

    if input_tokens is not None and output_tokens is not None:
        return TokenUsage(input_tokens=int(input_tokens), output_tokens=int(output_tokens))

    return None


class UsageTracker:
    def __init__(self, pricing: dict[str, dict[str, float]] | None = None):
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._call_count: int = 0
        self._per_model: dict[str, ModelUsage] = {}
        self._pricing: dict[str, dict[str, float]] = {**DEFAULT_PRICING}

        if pricing:
            for model_id, prices in pricing.items():
                self._pricing[model_id] = prices

    @classmethod
    def register_model_pricing(cls, model_id: str, input_price: float, output_price: float) -> None:
        """Register or update pricing for a model in the global DEFAULT_PRICING.

        Args:
            model_id: The model identifier.
            input_price: Price per input token (USD).
            output_price: Price per output token (USD).
        """
        global DEFAULT_PRICING
        DEFAULT_PRICING[model_id] = {"input": input_price, "output": output_price}

    @classmethod
    def load_pricing_from_file(cls, path: str) -> None:
        """Load pricing from a JSON file and merge into the global DEFAULT_PRICING.

        JSON format: {"model_id": {"input": price, "output": price}, ...}

        Args:
            path: Path to the JSON file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file has invalid JSON format or invalid pricing structure.
        """
        global DEFAULT_PRICING

        try:
            with open(path, "r", encoding="utf-8") as f:
                pricing_data = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Pricing file not found: {path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in pricing file: {e}")

        if not isinstance(pricing_data, dict):
            raise ValueError("Pricing file must contain a JSON object (dict)")

        for model_id, prices in pricing_data.items():
            if not isinstance(prices, dict):
                raise ValueError(
                    f"Invalid pricing for model '{model_id}': expected dict, got {type(prices).__name__}"
                )
            if "input" not in prices or "output" not in prices:
                raise ValueError(
                    f"Invalid pricing for model '{model_id}': must contain 'input' and 'output' keys"
                )
            if not isinstance(prices["input"], (int, float)) or not isinstance(prices["output"], (int, float)):
                raise ValueError(
                    f"Invalid pricing for model '{model_id}': 'input' and 'output' must be numbers"
                )

        for model_id, prices in pricing_data.items():
            DEFAULT_PRICING[model_id] = {"input": float(prices["input"]), "output": float(prices["output"])}

    @property
    def input_tokens(self) -> int:
        return self._input_tokens

    @property
    def output_tokens(self) -> int:
        return self._output_tokens

    @property
    def total_tokens(self) -> int:
        return self._input_tokens + self._output_tokens

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def per_model(self) -> dict[str, ModelUsage]:
        return self._per_model.copy()

    def _get_or_create_model_usage(self, model_id: str) -> ModelUsage:
        if model_id not in self._per_model:
            self._per_model[model_id] = ModelUsage(model_id=model_id)
        return self._per_model[model_id]

    def record(
        self,
        input_tokens: int,
        output_tokens: int,
        model_id: str | None = None,
    ) -> None:
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens
        self._call_count += 1

        if model_id:
            model_usage = self._get_or_create_model_usage(model_id)
            model_usage.input_tokens += input_tokens
            model_usage.output_tokens += output_tokens
            model_usage.call_count += 1

    def record_token_usage(self, token_usage: TokenUsage, model_id: str | None = None) -> None:
        if token_usage:
            self.record(
                input_tokens=token_usage.input_tokens,
                output_tokens=token_usage.output_tokens,
                model_id=model_id,
            )

    def record_from_response(
        self,
        response: Any,
        model_id: str | None = None,
        fallback_input_text: str | None = None,
        fallback_output_text: str | None = None,
    ) -> TokenUsage:
        token_usage = extract_token_usage_from_response(response)

        if token_usage is None:
            input_tokens = estimate_tokens(fallback_input_text)
            output_tokens = estimate_tokens(fallback_output_text)
            token_usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)

        self.record_token_usage(token_usage, model_id=model_id)
        return token_usage

    def get_total_cost(self) -> float:
        total_cost = 0.0

        for model_id, model_usage in self._per_model.items():
            prices = self._find_prices(model_id)
            if prices:
                total_cost += model_usage.input_tokens * prices.get("input", 0)
                total_cost += model_usage.output_tokens * prices.get("output", 0)

        return total_cost

    def _find_prices(self, model_id: str) -> dict[str, float] | None:
        if model_id in self._pricing:
            return self._pricing[model_id]

        for key in self._pricing:
            if key in model_id or model_id.endswith(key):
                return self._pricing[key]

        return None

    def reset(self) -> None:
        self._input_tokens = 0
        self._output_tokens = 0
        self._call_count = 0
        self._per_model = {}

    def refresh_pricing(self) -> None:
        """Refresh the instance's pricing table with the latest global DEFAULT_PRICING.

        This method should be called after using `register_model_pricing` or
        `load_pricing_from_file` if you want existing UsageTracker instances
        to use the updated pricing.
        """
        self._pricing = {**DEFAULT_PRICING}

    def get_summary(self) -> UsageSummary:
        return UsageSummary(
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self.total_tokens,
            call_count=self._call_count,
            total_cost=self.get_total_cost(),
            per_model=self._per_model.copy(),
        )

    def dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "total_tokens": self.total_tokens,
            "call_count": self._call_count,
            "total_cost": self.get_total_cost(),
            "per_model": {
                model_id: {
                    "input_tokens": m.input_tokens,
                    "output_tokens": m.output_tokens,
                    "total_tokens": m.total_tokens,
                    "call_count": m.call_count,
                }
                for model_id, m in self._per_model.items()
            },
        }
