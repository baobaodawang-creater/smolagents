# coding=utf-8
# Copyright 2024 HuggingFace Inc.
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

from unittest.mock import MagicMock

import pytest

from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage
from smolagents.usage_tracker import (
    DEFAULT_PRICING,
    ModelUsage,
    UsageSummary,
    UsageTracker,
    estimate_tokens,
    extract_token_usage_from_response,
)


class TestUsageTracker:
    def test_single_call_accumulation(self):
        """Test that a single call's token usage is correctly accumulated."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50)

        assert tracker.input_tokens == 100
        assert tracker.output_tokens == 50
        assert tracker.total_tokens == 150
        assert tracker.call_count == 1

    def test_multiple_calls_accumulation(self):
        """Test that multiple calls' token usage are correctly accumulated."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50)
        tracker.record(input_tokens=200, output_tokens=100)
        tracker.record(input_tokens=150, output_tokens=75)

        assert tracker.input_tokens == 450
        assert tracker.output_tokens == 225
        assert tracker.total_tokens == 675
        assert tracker.call_count == 3

    def test_record_token_usage(self):
        """Test that record_token_usage works correctly."""
        tracker = UsageTracker()
        token_usage = TokenUsage(input_tokens=100, output_tokens=50)

        tracker.record_token_usage(token_usage)

        assert tracker.input_tokens == 100
        assert tracker.output_tokens == 50
        assert tracker.call_count == 1

    def test_different_model_grouping(self):
        """Test that token usage is correctly grouped by model_id."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50, model_id="gpt-4o")
        tracker.record(input_tokens=200, output_tokens=100, model_id="gpt-4o")
        tracker.record(input_tokens=150, output_tokens=75, model_id="gpt-4o-mini")

        per_model = tracker.per_model

        assert len(per_model) == 2
        assert "gpt-4o" in per_model
        assert "gpt-4o-mini" in per_model

        gpt_4o_usage = per_model["gpt-4o"]
        assert gpt_4o_usage.input_tokens == 300
        assert gpt_4o_usage.output_tokens == 150
        assert gpt_4o_usage.call_count == 2

        gpt_4o_mini_usage = per_model["gpt-4o-mini"]
        assert gpt_4o_mini_usage.input_tokens == 150
        assert gpt_4o_mini_usage.output_tokens == 75
        assert gpt_4o_mini_usage.call_count == 1

    def test_cost_calculation(self):
        """Test that cost calculation is correct."""
        tracker = UsageTracker()

        input_tokens = 1000000
        output_tokens = 500000

        tracker.record(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_id="gpt-4o",
        )

        expected_cost = (
            input_tokens * DEFAULT_PRICING["gpt-4o"]["input"]
            + output_tokens * DEFAULT_PRICING["gpt-4o"]["output"]
        )

        total_cost = tracker.get_total_cost()

        assert abs(total_cost - expected_cost) < 1e-10

    def test_cost_calculation_multiple_models(self):
        """Test that cost calculation works with multiple models."""
        tracker = UsageTracker()

        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="gpt-4o")
        tracker.record(input_tokens=2000000, output_tokens=1000000, model_id="gpt-4o-mini")

        expected_cost = (
            1000000 * DEFAULT_PRICING["gpt-4o"]["input"]
            + 500000 * DEFAULT_PRICING["gpt-4o"]["output"]
            + 2000000 * DEFAULT_PRICING["gpt-4o-mini"]["input"]
            + 1000000 * DEFAULT_PRICING["gpt-4o-mini"]["output"]
        )

        total_cost = tracker.get_total_cost()

        assert abs(total_cost - expected_cost) < 1e-10

    def test_custom_pricing_override(self):
        """Test that custom pricing overrides default pricing."""
        custom_pricing = {
            "gpt-4o": {"input": 5.0 / 1000000, "output": 20.0 / 1000000},
        }

        tracker = UsageTracker(pricing=custom_pricing)

        input_tokens = 1000000
        output_tokens = 500000

        tracker.record(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_id="gpt-4o",
        )

        expected_cost = (
            input_tokens * custom_pricing["gpt-4o"]["input"]
            + output_tokens * custom_pricing["gpt-4o"]["output"]
        )

        total_cost = tracker.get_total_cost()

        assert abs(total_cost - expected_cost) < 1e-10

    def test_custom_pricing_additional_model(self):
        """Test that custom pricing adds new models to the pricing table."""
        custom_pricing = {
            "custom-model": {"input": 0.001 / 1000000, "output": 0.002 / 1000000},
        }

        tracker = UsageTracker(pricing=custom_pricing)

        tracker.record(
            input_tokens=1000000,
            output_tokens=500000,
            model_id="custom-model",
        )

        expected_cost = (
            1000000 * custom_pricing["custom-model"]["input"]
            + 500000 * custom_pricing["custom-model"]["output"]
        )

        total_cost = tracker.get_total_cost()

        assert abs(total_cost - expected_cost) < 1e-10

    def test_reset(self):
        """Test that reset clears all accumulated data."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50, model_id="gpt-4o")
        tracker.record(input_tokens=200, output_tokens=100, model_id="gpt-4o-mini")

        tracker.reset()

        assert tracker.input_tokens == 0
        assert tracker.output_tokens == 0
        assert tracker.total_tokens == 0
        assert tracker.call_count == 0
        assert len(tracker.per_model) == 0

    def test_get_summary(self):
        """Test that get_summary returns a correct UsageSummary."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50, model_id="gpt-4o")
        tracker.record(input_tokens=200, output_tokens=100, model_id="gpt-4o-mini")

        summary = tracker.get_summary()

        assert isinstance(summary, UsageSummary)
        assert summary.input_tokens == 300
        assert summary.output_tokens == 150
        assert summary.total_tokens == 450
        assert summary.call_count == 2
        assert len(summary.per_model) == 2

        dict_summary = summary.dict()
        assert dict_summary["input_tokens"] == 300
        assert dict_summary["output_tokens"] == 150
        assert dict_summary["total_tokens"] == 450
        assert dict_summary["call_count"] == 2

    def test_tracker_dict(self):
        """Test that dict method returns correct dictionary."""
        tracker = UsageTracker()

        tracker.record(input_tokens=100, output_tokens=50, model_id="gpt-4o")

        tracker_dict = tracker.dict()

        assert tracker_dict["input_tokens"] == 100
        assert tracker_dict["output_tokens"] == 50
        assert tracker_dict["total_tokens"] == 150
        assert tracker_dict["call_count"] == 1
        assert "gpt-4o" in tracker_dict["per_model"]

    def test_model_usage_total_tokens_property(self):
        """Test that ModelUsage.total_tokens property works correctly."""
        model_usage = ModelUsage(model_id="test-model", input_tokens=100, output_tokens=50, call_count=1)

        assert model_usage.total_tokens == 150


class TestTokenEstimation:
    def test_estimate_tokens_none(self):
        """Test that estimate_tokens returns 0 for None."""
        assert estimate_tokens(None) == 0

    def test_estimate_tokens_empty_string(self):
        """Test that estimate_tokens returns at least 1 for non-None input."""
        result = estimate_tokens("")
        assert result >= 1

    def test_estimate_tokens_english_text(self):
        """Test that estimate_tokens works for English text."""
        text = "Hello world! This is a test."
        result = estimate_tokens(text)
        assert result > 0

    def test_estimate_tokens_chinese_text(self):
        """Test that estimate_tokens works for Chinese text."""
        text = "你好世界"
        result = estimate_tokens(text)
        assert result > 0

    def test_estimate_tokens_mixed_text(self):
        """Test that estimate_tokens works for mixed English and Chinese text."""
        text = "Hello 你好 world 世界"
        result = estimate_tokens(text)
        assert result > 0


class TestExtractTokenUsage:
    def test_extract_from_response_with_usage(self):
        """Test extracting token usage from a response with usage field."""
        mock_response = MagicMock()
        mock_response.usage = MagicMock()
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50

        token_usage = extract_token_usage_from_response(mock_response)

        assert token_usage is not None
        assert token_usage.input_tokens == 100
        assert token_usage.output_tokens == 50

    def test_extract_from_response_with_input_output_tokens(self):
        """Test extracting token usage from a response with input_tokens/output_tokens."""
        mock_response = MagicMock()
        mock_response.usage = MagicMock()
        mock_response.usage.prompt_tokens = None
        mock_response.usage.input_tokens = 100
        mock_response.usage.completion_tokens = None
        mock_response.usage.output_tokens = 50

        token_usage = extract_token_usage_from_response(mock_response)

        assert token_usage is not None
        assert token_usage.input_tokens == 100
        assert token_usage.output_tokens == 50

    def test_extract_from_response_no_usage(self):
        """Test that None is returned when response has no usage."""
        mock_response = MagicMock()
        mock_response.usage = None

        token_usage = extract_token_usage_from_response(mock_response)

        assert token_usage is None

    def test_extract_from_none_response(self):
        """Test that None is returned for None response."""
        token_usage = extract_token_usage_from_response(None)

        assert token_usage is None


class TestRecordFromResponse:
    def test_record_from_response_with_usage(self):
        """Test record_from_response when response has usage."""
        tracker = UsageTracker()
        mock_response = MagicMock()
        mock_response.usage = MagicMock()
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50

        token_usage = tracker.record_from_response(mock_response, model_id="gpt-4o")

        assert token_usage.input_tokens == 100
        assert token_usage.output_tokens == 50
        assert tracker.input_tokens == 100
        assert tracker.output_tokens == 50

    def test_record_from_response_without_usage(self):
        """Test record_from_response when response has no usage (uses fallback estimation)."""
        tracker = UsageTracker()
        mock_response = MagicMock()
        mock_response.usage = None

        input_text = "Hello world! This is a test input."
        output_text = "This is the test output."

        token_usage = tracker.record_from_response(
            mock_response,
            model_id="gpt-4o",
            fallback_input_text=input_text,
            fallback_output_text=output_text,
        )

        assert token_usage is not None
        assert tracker.input_tokens > 0
        assert tracker.output_tokens > 0


class TestModelIntegration:
    def test_model_has_usage_tracker(self):
        """Test that Model instances have a usage_tracker attribute."""
        model = Model()

        assert hasattr(model, "usage_tracker")
        assert isinstance(model.usage_tracker, UsageTracker)

    def test_model_call_records_usage(self, monkeypatch):
        """Test that model.__call__ records token usage."""

        class TestModel(Model):
            def generate(self, messages, **kwargs):
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Test response",
                    token_usage=TokenUsage(input_tokens=100, output_tokens=50),
                )

        model = TestModel()
        model.model_id = "gpt-4o"

        messages = [ChatMessage(role=MessageRole.USER, content="Test message")]
        response = model(messages)

        assert model.usage_tracker.input_tokens == 100
        assert model.usage_tracker.output_tokens == 50
        assert model.usage_tracker.call_count == 1
        assert "gpt-4o" in model.usage_tracker.per_model

    def test_model_call_no_token_usage(self, monkeypatch):
        """Test that model.__call__ doesn't record when token_usage is None."""

        class TestModel(Model):
            def generate(self, messages, **kwargs):
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Test response",
                    token_usage=None,
                )

        model = TestModel()
        model.model_id = "gpt-4o"

        messages = [ChatMessage(role=MessageRole.USER, content="Test message")]
        response = model(messages)

        assert model.usage_tracker.input_tokens == 0
        assert model.usage_tracker.output_tokens == 0
        assert model.usage_tracker.call_count == 0

    def test_model_tracker_reset(self, monkeypatch):
        """Test that model's usage_tracker can be reset."""

        class TestModel(Model):
            def generate(self, messages, **kwargs):
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Test response",
                    token_usage=TokenUsage(input_tokens=100, output_tokens=50),
                )

        model = TestModel()
        model.model_id = "gpt-4o"

        messages = [ChatMessage(role=MessageRole.USER, content="Test message")]
        model(messages)

        assert model.usage_tracker.input_tokens == 100

        model.usage_tracker.reset()

        assert model.usage_tracker.input_tokens == 0
        assert model.usage_tracker.output_tokens == 0


class TestModelPriceMatching:
    def test_exact_model_match(self):
        """Test that exact model ID matches pricing."""
        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="gpt-4o")

        expected_cost = (
            1000000 * DEFAULT_PRICING["gpt-4o"]["input"]
            + 500000 * DEFAULT_PRICING["gpt-4o"]["output"]
        )

        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10

    def test_model_with_provider_prefix(self):
        """Test that model with provider prefix matches pricing."""
        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="openai/gpt-4o")

        expected_cost = (
            1000000 * DEFAULT_PRICING["gpt-4o"]["input"]
            + 500000 * DEFAULT_PRICING["gpt-4o"]["output"]
        )

        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10

    def test_claude_model_with_version(self):
        """Test that Claude model with version suffix matches pricing."""
        tracker = UsageTracker()
        tracker.record(
            input_tokens=1000000,
            output_tokens=500000,
            model_id="anthropic/claude-3-5-sonnet-20240620",
        )

        expected_cost = (
            1000000 * DEFAULT_PRICING["claude-3-5-sonnet"]["input"]
            + 500000 * DEFAULT_PRICING["claude-3-5-sonnet"]["output"]
        )

        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10

    def test_unknown_model_no_cost(self):
        """Test that unknown model contributes $0 to cost."""
        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="unknown-model")

        assert tracker.get_total_cost() == 0


@pytest.fixture
def restore_default_pricing():
    """Fixture to save and restore DEFAULT_PRICING after tests."""
    original_pricing = {**DEFAULT_PRICING}
    yield
    DEFAULT_PRICING.clear()
    DEFAULT_PRICING.update(original_pricing)


class TestRegisterModelPricing:
    def test_register_new_model_correct_cost(self, restore_default_pricing):
        """Test that register_model_pricing registers new model and cost is calculated correctly."""
        UsageTracker.register_model_pricing(
            "new-custom-model",
            input_price=1.0 / 1000000,
            output_price=2.0 / 1000000,
        )

        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="new-custom-model")

        expected_cost = 1000000 * (1.0 / 1000000) + 500000 * (2.0 / 1000000)
        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10

    def test_register_override_existing_model(self, restore_default_pricing):
        """Test that register_model_pricing can override existing model pricing."""
        original_gpt4o_input = DEFAULT_PRICING["gpt-4o"]["input"]
        original_gpt4o_output = DEFAULT_PRICING["gpt-4o"]["output"]

        new_input_price = 5.0 / 1000000
        new_output_price = 20.0 / 1000000

        UsageTracker.register_model_pricing("gpt-4o", input_price=new_input_price, output_price=new_output_price)

        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="gpt-4o")

        expected_cost = 1000000 * new_input_price + 500000 * new_output_price
        original_expected_cost = 1000000 * original_gpt4o_input + 500000 * original_gpt4o_output

        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10
        assert tracker.get_total_cost() != original_expected_cost

    def test_refresh_pricing_updates_existing_instance(self, restore_default_pricing):
        """Test that refresh_pricing updates an existing tracker's pricing."""
        tracker = UsageTracker()

        UsageTracker.register_model_pricing(
            "refresh-test-model",
            input_price=3.0 / 1000000,
            output_price=6.0 / 1000000,
        )

        tracker.refresh_pricing()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="refresh-test-model")

        expected_cost = 1000000 * (3.0 / 1000000) + 500000 * (6.0 / 1000000)
        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10


class TestLoadPricingFromFile:
    def test_load_pricing_from_file_success(self, tmp_path, restore_default_pricing):
        """Test that load_pricing_from_file successfully loads pricing from JSON file."""
        pricing_file = tmp_path / "pricing.json"
        pricing_data = {
            "file-model-1": {"input": 0.5 / 1000000, "output": 1.0 / 1000000},
            "file-model-2": {"input": 2.0 / 1000000, "output": 4.0 / 1000000},
        }

        import json

        with open(pricing_file, "w", encoding="utf-8") as f:
            json.dump(pricing_data, f)

        UsageTracker.load_pricing_from_file(str(pricing_file))

        tracker = UsageTracker()
        tracker.record(input_tokens=1000000, output_tokens=500000, model_id="file-model-1")

        expected_cost = 1000000 * (0.5 / 1000000) + 500000 * (1.0 / 1000000)
        assert abs(tracker.get_total_cost() - expected_cost) < 1e-10

    def test_load_pricing_file_not_found(self):
        """Test that load_pricing_from_file raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError) as exc_info:
            UsageTracker.load_pricing_from_file("/nonexistent/path/pricing.json")

        assert "pricing file not found" in str(exc_info.value).lower()

    def test_load_pricing_invalid_json(self, tmp_path):
        """Test that load_pricing_from_file raises ValueError for invalid JSON."""
        invalid_file = tmp_path / "invalid.json"
        with open(invalid_file, "w", encoding="utf-8") as f:
            f.write("this is not valid JSON {{{")

        with pytest.raises(ValueError) as exc_info:
            UsageTracker.load_pricing_from_file(str(invalid_file))

        assert "invalid json" in str(exc_info.value).lower()

    def test_load_pricing_invalid_format_not_dict(self, tmp_path):
        """Test that load_pricing_from_file raises ValueError when JSON is not a dict."""
        pricing_file = tmp_path / "pricing.json"
        with open(pricing_file, "w", encoding="utf-8") as f:
            f.write('["this", "is", "a", "list"]')

        with pytest.raises(ValueError) as exc_info:
            UsageTracker.load_pricing_from_file(str(pricing_file))

        assert "json object" in str(exc_info.value).lower() or "dict" in str(exc_info.value).lower()

    def test_load_pricing_invalid_model_format(self, tmp_path):
        """Test that load_pricing_from_file raises ValueError when model pricing is not a dict."""
        pricing_file = tmp_path / "pricing.json"
        pricing_data = {"valid-model": {"input": 0.5, "output": 1.0}, "invalid-model": "not a dict"}

        import json

        with open(pricing_file, "w", encoding="utf-8") as f:
            json.dump(pricing_data, f)

        with pytest.raises(ValueError) as exc_info:
            UsageTracker.load_pricing_from_file(str(pricing_file))

        assert "invalid-model" in str(exc_info.value)

    def test_load_pricing_missing_keys(self, tmp_path):
        """Test that load_pricing_from_file raises ValueError when missing input/output keys."""
        pricing_file = tmp_path / "pricing.json"
        pricing_data = {"missing-keys": {"input_only": 0.5}}

        import json

        with open(pricing_file, "w", encoding="utf-8") as f:
            json.dump(pricing_data, f)

        with pytest.raises(ValueError) as exc_info:
            UsageTracker.load_pricing_from_file(str(pricing_file))

        assert "input" in str(exc_info.value).lower() or "output" in str(exc_info.value).lower()

    def test_load_pricing_non_numeric_values(self, tmp_path):
        """Test that load_pricing_from_file raises ValueError when prices are not numbers."""
        pricing_file = tmp_path / "pricing.json"
        pricing_data = {"bad-model": {"input": "not a number", "output": 1.0}}

        import json

        with open(pricing_file, "w", encoding="utf-8") as f:
            json.dump(pricing_data, f)

        with pytest.raises(ValueError) as exc_info:
            UsageTracker.load_pricing_from_file(str(pricing_file))

        assert "bad-model" in str(exc_info.value)
