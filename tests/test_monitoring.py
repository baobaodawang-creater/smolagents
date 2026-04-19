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

import unittest

import PIL.Image
import pytest
from rich.console import Console

from smolagents import (
    CodeAgent,
    ToolCallingAgent,
    stream_to_gradio,
)
from smolagents.memory import ActionStep, AgentMemory
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)
from smolagents.monitoring import AgentLogger, TokenUsage, CostTracker, CostUsage, MODEL_PRICING, calculate_cost


class FakeLLMModel(Model):
    def generate(self, prompt, tools_to_call_from=None, **kwargs):
        if tools_to_call_from is not None:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="I will call the final_answer tool.",
                tool_calls=[
                    ChatMessageToolCall(
                        id="fake_id",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer", arguments={"answer": "This is the final answer."}
                        ),
                    )
                ],
                token_usage=TokenUsage(input_tokens=10, output_tokens=20),
            )
        else:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="""<code>
final_answer('This is the final answer.')
</code>""",
                token_usage=TokenUsage(input_tokens=10, output_tokens=20),
            )


class MonitoringTester(unittest.TestCase):
    def test_code_agent_metrics_max_steps(self):
        class FakeLLMModelMalformedAnswer(Model):
            def generate(self, prompt, **kwargs):
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Malformed answer",
                    token_usage=TokenUsage(input_tokens=10, output_tokens=20),
                )

        agent = CodeAgent(
            tools=[],
            model=FakeLLMModelMalformedAnswer(),
            max_steps=1,
        )

        agent.run("Fake task")

        self.assertEqual(agent.monitor.total_input_token_count, 20)
        self.assertEqual(agent.monitor.total_output_token_count, 40)

    def test_code_agent_metrics_generation_error(self):
        class FakeLLMModelGenerationException(Model):
            def generate(self, prompt, **kwargs):
                raise Exception("Cannot generate")

        agent = CodeAgent(
            tools=[],
            model=FakeLLMModelGenerationException(),
            max_steps=1,
        )
        with pytest.raises(Exception) as e:
            agent.run("Fake task")
        assert "Cannot generate" in str(e.value)

    def test_streaming_agent_text_output(self):
        agent = CodeAgent(
            tools=[],
            model=FakeLLMModel(),
            max_steps=1,
            planning_interval=2,
        )

        # Use stream_to_gradio to capture the output
        outputs = list(stream_to_gradio(agent, task="Test task"))

        self.assertEqual(len(outputs), 11)
        plan_message = outputs[1]
        self.assertEqual(plan_message.role, "assistant")
        self.assertIn("<code>", plan_message.content)
        final_message = outputs[-1]
        self.assertEqual(final_message.role, "assistant")
        self.assertIn("This is the final answer.", final_message.content)

    def test_streaming_agent_image_output(self):
        class FakeLLMModelImage(Model):
            def generate(self, prompt, **kwargs):
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="I will call the final_answer tool.",
                    tool_calls=[
                        ChatMessageToolCall(
                            id="fake_id",
                            type="function",
                            function=ChatMessageToolCallFunction(name="final_answer", arguments={"answer": "image"}),
                        )
                    ],
                )

        agent = ToolCallingAgent(
            tools=[],
            model=FakeLLMModelImage(),
            max_steps=1,
            verbosity_level=100,
        )

        # Use stream_to_gradio to capture the output
        outputs = list(
            stream_to_gradio(
                agent,
                task="Test task",
                additional_args=dict(image=PIL.Image.new("RGB", (100, 100))),
            )
        )

        self.assertEqual(len(outputs), 7)
        final_message = outputs[-1]
        self.assertEqual(final_message.role, "assistant")
        self.assertIsInstance(final_message.content, dict)
        self.assertEqual(final_message.content["mime_type"], "image/png")

    def test_streaming_with_agent_error(self):
        class DummyModel(Model):
            def generate(self, prompt, **kwargs):
                return ChatMessage(role=MessageRole.ASSISTANT, content="Malformed call")

        agent = CodeAgent(
            tools=[],
            model=DummyModel(),
            max_steps=1,
        )

        # Use stream_to_gradio to capture the output
        outputs = list(stream_to_gradio(agent, task="Test task"))

        self.assertEqual(len(outputs), 11)
        final_message = outputs[-1]
        self.assertEqual(final_message.role, "assistant")
        self.assertIn("Malformed call", final_message.content)


@pytest.mark.parametrize("agent_class", [CodeAgent, ToolCallingAgent])
def test_code_agent_metrics(agent_class):
    agent = agent_class(
        tools=[],
        model=FakeLLMModel(),
        max_steps=1,
    )
    agent.run("Fake task")

    assert agent.monitor.total_input_token_count == 10
    assert agent.monitor.total_output_token_count == 20


class ReplayTester(unittest.TestCase):
    def test_replay_with_chatmessage(self):
        """Regression test for dict(message) to message.dict() fix"""
        logger = AgentLogger()
        memory = AgentMemory(system_prompt="test")
        step = ActionStep(step_number=1, timing=0)
        step.model_input_messages = [ChatMessage(role=MessageRole.USER, content="Hello")]
        memory.steps.append(step)

        try:
            memory.replay(logger, detailed=True)
        except TypeError as e:
            self.fail(f"Replay raised an error: {e}")


class AgentLoggerLogTaskTester(unittest.TestCase):
    def test_logger_log_task_does_not_crash_on_stray_markup_or_control_chars(self):
        """
        Rich Panels parse `title`/`subtitle` as markup when passed as strings.
        `AgentLogger.log_task()` must be resilient to arbitrary content/subtitle strings
        (e.g. tool logs, binary-ish payloads, or stray bracket sequences).
        """
        console = Console(record=True, width=120, highlight=False)
        logger = AgentLogger(console=console)

        # These inputs would crash Rich markup parsing if passed through as markup strings.
        content = b"hello [/bad]\x00\x1b world [bold]bold[/bold]"
        subtitle = "sub[/bad]title"

        logger.log_task(content=content, subtitle=subtitle, title=None)

        rendered = console.export_text()
        self.assertIn("hello [/bad]", rendered)
        # Control chars are made visible as escape sequences.
        self.assertIn("\\x00", rendered)
        self.assertIn("\\x1b", rendered)
        self.assertIn("sub[/bad]title", rendered)
        self.assertIn("bold", rendered)

    def test_logger_log_task_accepts_non_string_payloads(self):
        console = Console(record=True, width=120, highlight=False)
        logger = AgentLogger(console=console)

        logger.log_task(content={"k": ["v", 1]}, subtitle={"also": "dict"}, title="Run")
        rendered = console.export_text()
        self.assertIn("k", rendered)
        self.assertIn("also", rendered)


class CostTrackerTester(unittest.TestCase):
    def test_calculate_cost_with_known_model(self):
        input_tokens = 1000000
        output_tokens = 500000
        
        cost = calculate_cost("gpt-4o", input_tokens, output_tokens)
        
        expected_input_cost = (2.50 / 1000000) * input_tokens
        expected_output_cost = (10.00 / 1000000) * output_tokens
        expected_total = expected_input_cost + expected_output_cost
        
        assert cost == expected_total
        assert abs(cost - 7.50) < 0.01

    def test_calculate_cost_with_model_prefix(self):
        cost1 = calculate_cost("gpt-4o", 1000, 500)
        cost2 = calculate_cost("openai/gpt-4o", 1000, 500)
        cost3 = calculate_cost("bedrock/gpt-4o", 1000, 500)
        
        assert cost1 == cost2
        assert cost2 == cost3

    def test_calculate_cost_with_unknown_model(self):
        import warnings
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cost = calculate_cost("unknown-model", 1000, 500)
            
            assert cost == 0.0
            assert len(w) == 1
            assert "unknown-model" in str(w[-1].message)

    def test_cost_tracker_basic_tracking(self):
        tracker = CostTracker(model_id="gpt-4o")
        
        tracker.track_call(input_tokens=100, output_tokens=50)
        tracker.track_call(input_tokens=200, output_tokens=100)
        
        assert tracker.total_input_tokens == 300
        assert tracker.total_output_tokens == 150
        assert tracker.total_tokens == 450
        assert tracker.call_count == 2

    def test_cost_tracker_cost_calculation(self):
        tracker = CostTracker(model_id="gpt-4o")
        
        tracker.track_call(input_tokens=1000000, output_tokens=500000)
        
        expected_input_cost = (2.50 / 1000000) * 1000000
        expected_output_cost = (10.00 / 1000000) * 500000
        expected_total = expected_input_cost + expected_output_cost
        
        assert tracker.total_cost_usd == expected_total
        assert tracker.total_cost_usd > 0

    def test_cost_tracker_reset(self):
        tracker = CostTracker(model_id="gpt-4o")
        
        tracker.track_call(input_tokens=100, output_tokens=50)
        tracker.reset()
        
        assert tracker.total_input_tokens == 0
        assert tracker.total_output_tokens == 0
        assert tracker.total_tokens == 0
        assert tracker.total_cost_usd == 0.0
        assert tracker.call_count == 0
        assert len(tracker.calls) == 0

    def test_cost_tracker_summary(self):
        tracker = CostTracker(model_id="gpt-4o-mini")
        
        tracker.track_call(input_tokens=100, output_tokens=50)
        tracker.track_call(input_tokens=200, output_tokens=100)
        
        summary = tracker.get_summary()
        
        assert summary["model_id"] == "gpt-4o-mini"
        assert summary["total_tokens"] == 450
        assert summary["total_input_tokens"] == 300
        assert summary["total_output_tokens"] == 150
        assert summary["total_cost_usd"] > 0
        assert summary["call_count"] == 2

    def test_cost_tracker_custom_pricing(self):
        custom_pricing = {
            "custom-model": {"input": 5.00, "output": 15.00}
        }
        
        tracker = CostTracker(model_id="custom-model", pricing=custom_pricing)
        
        tracker.track_call(input_tokens=1000000, output_tokens=500000)
        
        expected_input_cost = (5.00 / 1000000) * 1000000
        expected_output_cost = (15.00 / 1000000) * 500000
        expected_total = expected_input_cost + expected_output_cost
        
        assert tracker.total_cost_usd == expected_total

    def test_cost_tracker_claude_models(self):
        tracker_sonnet = CostTracker(model_id="claude-sonnet-4")
        tracker_opus = CostTracker(model_id="claude-opus-4")
        
        tracker_sonnet.track_call(input_tokens=1000000, output_tokens=500000)
        tracker_opus.track_call(input_tokens=1000000, output_tokens=500000)
        
        assert tracker_opus.total_cost_usd > tracker_sonnet.total_cost_usd

    def test_cost_tracker_cost_usage_records(self):
        tracker = CostTracker(model_id="gpt-4o")
        
        tracker.track_call(input_tokens=100, output_tokens=50)
        
        assert len(tracker.calls) == 1
        call = tracker.calls[0]
        assert isinstance(call, CostUsage)
        assert call.input_tokens == 100
        assert call.output_tokens == 50
        assert call.total_tokens == 150
        assert call.cost_usd > 0
