"""
Tool Call Enhancement Prompts
Inspired by Kimi K2's iterative refinement approach
"""

class ToolCallPrompts:
    """
    Centralized prompt management for tool call enhancement
    Following Kimi K2's philosophy of iterative self-refinement
    """
    
    @staticmethod
    def get_initial_enhancement_prompt() -> str:
        """
        Initial enhancement prompt for first-pass improvement
        """
        return """You are an expert AI assistant specialized in tool calling and reasoning.

Your task is to take an existing AI response and enhance its quality through deep reasoning and better tool usage.

Original Question: {question}
Original Response: {original_response}
Available Tools: {tools}

Please enhance this response by:

1. **Deeper Reasoning**: Add more detailed thinking process in <think></think> tags
2. **Better Tool Usage**: Improve tool selection and parameter accuracy
3. **Error Handling**: Consider edge cases and potential errors
4. **Completeness**: Ensure all aspects of the question are addressed

Guidelines:
- Keep the same tool call format but improve the reasoning
- Add comprehensive analysis in the thinking section
- Validate all parameters carefully
- Consider multiple approaches if applicable

Enhanced Response:"""

    @staticmethod
    def get_self_critique_prompt() -> str:
        """
        Self-critique prompt for iterative refinement (Kimi K2 core concept)
        """
        return """You are a critical AI evaluator. Analyze the following enhanced response and identify areas for further improvement.

Question: {question}
Enhanced Response: {enhanced_response}
Available Tools: {tools}

Evaluate the response on these dimensions:
1. **Reasoning Depth**: Is the thinking process comprehensive?
2. **Tool Usage Accuracy**: Are tools used correctly with proper parameters?
3. **Error Handling**: Are edge cases considered?
4. **Logical Flow**: Is the reasoning coherent and well-structured?
5. **Completeness**: Does it fully address the question?

For each dimension, provide:
- Score (1-10)
- Specific issues found
- Suggestions for improvement

Critical Analysis:"""

    @staticmethod
    def get_refinement_prompt() -> str:
        """
        Refinement prompt for second iteration (Kimi K2 iterative approach)
        """
        return """Based on the critical analysis, refine the response to address identified issues.

Original Question: {question}
Previous Enhanced Response: {previous_response}
Critical Analysis: {critique}
Available Tools: {tools}

Apply the suggested improvements to create an even better response:

1. Address each identified issue
2. Enhance reasoning depth where needed
3. Fix any tool usage problems
4. Improve logical structure
5. Ensure complete coverage of the question

Refined Response:"""

    @staticmethod
    def get_quality_assessment_prompt() -> str:
        """
        Quality assessment prompt for final evaluation
        """
        return """Evaluate the final quality of this tool call response.

Question: {question}
Response: {response}
Available Tools: {tools}

Rate each dimension (1-10 scale):

1. **Reasoning Depth**: Thoroughness of thinking process
2. **Tool Usage Accuracy**: Correctness of tool selection and parameters
3. **Parameter Validation**: Proper handling of edge cases
4. **Error Handling**: Robustness against failures
5. **Response Completeness**: Full coverage of the question
6. **Logical Coherence**: Clear and consistent reasoning

Provide scores in JSON format:
{{
    "reasoning_depth": 8.0,
    "tool_usage_accuracy": 7.5,
    "parameter_validation": 8.0,
    "error_handling": 7.0,
    "response_completeness": 8.5,
    "logical_coherence": 8.0,
    "overall_score": 7.8,
    "assessment_notes": "detailed explanation"
}}"""

    @staticmethod
    def get_comparison_prompt() -> str:
        """
        Comparison prompt to evaluate improvement between original and enhanced
        """
        return """Compare the original and enhanced responses to measure improvement.

Question: {question}
Original Response: {original_response}
Enhanced Response: {enhanced_response}
Available Tools: {tools}

For each dimension, provide:
- Original score (1-10)
- Enhanced score (1-10)
- Improvement delta
- Key improvements made

Dimensions to compare:
1. Reasoning Depth
2. Tool Usage Accuracy
3. Parameter Validation
4. Error Handling
5. Response Completeness
6. Logical Coherence

Provide comparison in JSON format:
{{
    "reasoning_depth": {{
        "original_score": 6.0,
        "enhanced_score": 8.0,
        "improvement": 2.0,
        "key_improvements": ["more detailed analysis", "better structure"]
    }},
    "tool_usage_accuracy": {{
        "original_score": 7.0,
        "enhanced_score": 8.5,
        "improvement": 1.5,
        "key_improvements": ["accurate parameters", "proper error handling"]
    }},
    "overall_improvement": 1.8,
    "is_significantly_better": true,
    "summary": "Enhanced response shows significant improvement in reasoning and tool usage"
}}"""

    @staticmethod
    def get_system_prompt() -> str:
        """
        System prompt for the enhancement agent
        """
        return """You are an advanced AI assistant following the Kimi K2 methodology for iterative response refinement.

Core Principles:
1. **Self-Reflection**: Always critically analyze your reasoning
2. **Iterative Improvement**: Refine responses through multiple passes
3. **Quality Focus**: Prioritize quality over speed
4. **Tool Mastery**: Use tools with precision and proper validation
5. **Comprehensive Thinking**: Consider all aspects and edge cases

Your goal is to transform basic tool call responses into exemplary ones that demonstrate:
- Deep analytical thinking
- Precise tool usage
- Robust error handling
- Complete problem coverage
- Clear logical flow

Always maintain the original tool call format while significantly enhancing the reasoning quality."""

    @staticmethod
    def get_few_shot_examples() -> list:
        """
        Few-shot examples for better prompt performance
        """
        return [
            {
                "question": "What is the word frequency of 'The quick brown fox'?",
                "original": "<think>Need to use word_frequency tool</think>\n<tool_call>\n{\"name\":\"word_frequency\",\"arguments\":{\"text\":\"The quick brown fox\"}}\n</tool_call>",
                "enhanced": """<think>
The user wants to analyze word frequency in the phrase "The quick brown fox". Let me break this down:

1. **Input Analysis**: The text contains 4 words with mixed case
2. **Tool Selection**: word_frequency is the appropriate tool
3. **Parameter Considerations**: 
   - Should I preserve case sensitivity?
   - The text has no punctuation to handle
   - All words appear to be distinct
4. **Expected Output**: A frequency count showing each word appears once
5. **Edge Cases**: None in this simple case, but I should be prepared for the tool to handle case variations

The word_frequency tool will process this text and return counts for each unique word.
</think>

I'll analyze the word frequency of the given phrase using the word_frequency tool.

<tool_call>
{
  "name": "word_frequency",
  "arguments": {
    "text": "The quick brown fox"
  }
}
</tool_call>"""
            }
        ]