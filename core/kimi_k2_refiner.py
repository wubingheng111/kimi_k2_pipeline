"""
Kimi K2 Iterative Refiner
Implements the core Kimi K2 methodology for iterative response enhancement
"""

import asyncio
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.model_client import ModelClient
from prompts.tool_call_prompts import ToolCallPrompts


@dataclass
class RefinementResult:
    """Result of a single refinement iteration"""
    iteration: int
    response: str
    quality_scores: Dict[str, float]
    critique: str
    improvements: List[str]
    timestamp: datetime


@dataclass
class QualityMetrics:
    """Quality assessment metrics"""
    reasoning_depth: float
    tool_usage_accuracy: float
    parameter_validation: float
    error_handling: float
    response_completeness: float
    logical_coherence: float
    overall_score: float
    assessment_notes: str


class KimiK2Refiner:
    """
    Kimi K2 Iterative Response Refiner
    
    Core methodology:
    1. Initial Enhancement - Transform basic response into detailed one
    2. Self-Critique - Critically analyze the enhanced response
    3. Iterative Refinement - Apply improvements based on critique
    4. Quality Validation - Ensure quality threshold is met
    5. Final Assessment - Compare with original and validate improvement
    
    This follows the Kimi K2 philosophy of continuous self-improvement
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.model_client = ModelClient()
        self.prompts = ToolCallPrompts()
        self.logger = self._setup_logger()
        
        # Quality thresholds
        self.min_quality_threshold = self.config.get('min_quality_threshold', 7.5)
        self.improvement_threshold = self.config.get('improvement_threshold', 1.0)
        self.max_iterations = self.config.get('max_iterations', 3)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for the refiner"""
        return {
            'min_quality_threshold': 7.5,  # Minimum overall quality score
            'improvement_threshold': 1.0,   # Minimum improvement per iteration
            'max_iterations': 3,            # Maximum refinement iterations
            'temperature': 0.2,             # Low temperature for consistency
            'max_tokens': 3000,            # Token limit for responses
            'critique_temperature': 0.1,    # Even lower for critique
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for refinement process"""
        logger = logging.getLogger('KimiK2Refiner')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    async def refine_response(self, question: str, original_response: str, 
                            tools: str) -> Tuple[str, List[RefinementResult]]:
        """
        Main refinement pipeline following Kimi K2 methodology
        
        Args:
            question: Original user question
            original_response: Initial AI response to improve
            tools: Available tools description
            
        Returns:
            Tuple of (final_refined_response, refinement_history)
        """
        self.logger.info(f"Starting Kimi K2 refinement for question: {question[:100]}...")
        
        refinement_history = []
        current_response = original_response
        
        # Step 1: Initial Enhancement
        self.logger.info("Step 1: Initial enhancement")
        enhanced_response = await self._initial_enhancement(question, current_response, tools)
        
        # Assess initial enhancement quality
        initial_quality = await self._assess_quality(question, enhanced_response, tools)
        refinement_history.append(RefinementResult(
            iteration=0,
            response=enhanced_response,
            quality_scores=initial_quality.__dict__,
            critique="Initial enhancement completed",
            improvements=["Added detailed reasoning", "Improved tool usage"],
            timestamp=datetime.now()
        ))
        
        current_response = enhanced_response
        best_response = enhanced_response
        best_quality = initial_quality.overall_score
        
        # Step 2-N: Iterative Refinement
        for iteration in range(1, self.max_iterations + 1):
            self.logger.info(f"Step {iteration + 1}: Refinement iteration {iteration}")
            
            # Self-critique
            critique = await self._self_critique(question, current_response, tools)
            
            # Check if critique suggests improvements are needed
            if not self._needs_refinement(critique, initial_quality.overall_score):
                self.logger.info(f"Quality threshold met at iteration {iteration-1}")
                break
            
            # Apply refinement
            refined_response = await self._apply_refinement(
                question, current_response, critique, tools
            )
            
            # Assess refined quality
            refined_quality = await self._assess_quality(question, refined_response, tools)
            
            # Check for improvement
            improvement = refined_quality.overall_score - best_quality
            if improvement > 0.2:  # Significant improvement
                best_response = refined_response
                best_quality = refined_quality.overall_score
                self.logger.info(f"Quality improved: {best_quality:.2f} (+{improvement:.2f})")
            else:
                self.logger.info(f"No significant improvement in iteration {iteration}")
            
            # Record refinement result
            refinement_history.append(RefinementResult(
                iteration=iteration,
                response=refined_response,
                quality_scores=refined_quality.__dict__,
                critique=critique,
                improvements=self._extract_improvements(critique),
                timestamp=datetime.now()
            ))
            
            current_response = refined_response
            
            # Early termination if quality is excellent
            if refined_quality.overall_score >= 9.0:
                self.logger.info("Excellent quality achieved, stopping refinement")
                break
        
        # Step 3: Final Validation
        final_comparison = await self._compare_responses(
            question, original_response, best_response, tools
        )
        
        self.logger.info(f"Refinement completed. Final quality: {best_quality:.2f}")
        
        return best_response, refinement_history
    
    async def _initial_enhancement(self, question: str, original_response: str, tools: str) -> str:
        """Step 1: Initial enhancement of the response"""
        prompt = self.prompts.get_initial_enhancement_prompt().format(
            question=question,
            original_response=original_response,
            tools=tools
        )
        
        messages = [
            {"role": "system", "content": self.prompts.get_system_prompt()},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = await self.model_client.create_completion(
                messages=messages,
                temperature=self.config['temperature'],
                max_tokens=self.config['max_tokens']
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Initial enhancement failed: {e}")
            return original_response
    
    async def _self_critique(self, question: str, response: str, tools: str) -> str:
        """Step 2: Self-critique for identifying improvement areas"""
        prompt = self.prompts.get_self_critique_prompt().format(
            question=question,
            enhanced_response=response,
            tools=tools
        )
        
        try:
            response_obj = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are a critical AI evaluator focused on quality improvement."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config.get('critique_temperature', 0.1),
                max_tokens=2000
            )
            
            return response_obj.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Self-critique failed: {e}")
            return "No specific improvements identified."
    
    async def _apply_refinement(self, question: str, previous_response: str, 
                              critique: str, tools: str) -> str:
        """Step 3: Apply refinement based on critique"""
        prompt = self.prompts.get_refinement_prompt().format(
            question=question,
            previous_response=previous_response,
            critique=critique,
            tools=tools
        )
        
        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": self.prompts.get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config['temperature'],
                max_tokens=self.config['max_tokens']
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Refinement application failed: {e}")
            return previous_response
    
    async def _assess_quality(self, question: str, response: str, tools: str) -> QualityMetrics:
        """Step 4: Assess response quality"""
        try:
            prompt = self.prompts.get_quality_assessment_prompt().format(
                question=question,
                response=response,
                tools=tools
            )
        except KeyError as e:
            self.logger.error(f"提示模板格式化错误: {e}")
            # 使用简化的提示
            prompt = f"""评估以下回答的质量：

问题: {question}
回答: {response}
工具: {tools}

请以JSON格式返回评分（1-10分）：
{{
    "reasoning_depth": 7.0,
    "tool_usage_accuracy": 8.0,
    "parameter_validation": 7.5,
    "error_handling": 7.0,
    "response_completeness": 8.5,
    "logical_coherence": 8.0,
    "overall_score": 7.7,
    "assessment_notes": "整体质量良好"
}}"""
        
        try:
            assessment_response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are a precise quality evaluator. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,  # Deterministic for assessment
                max_tokens=1000
            )
            
            # Parse JSON response
            assessment_text = assessment_response.choices[0].message.content.strip()
            
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', assessment_text, re.DOTALL)
            if json_match:
                assessment_data = json.loads(json_match.group())
                
                return QualityMetrics(
                    reasoning_depth=assessment_data.get('reasoning_depth', 5.0),
                    tool_usage_accuracy=assessment_data.get('tool_usage_accuracy', 5.0),
                    parameter_validation=assessment_data.get('parameter_validation', 5.0),
                    error_handling=assessment_data.get('error_handling', 5.0),
                    response_completeness=assessment_data.get('response_completeness', 5.0),
                    logical_coherence=assessment_data.get('logical_coherence', 5.0),
                    overall_score=assessment_data.get('overall_score', 5.0),
                    assessment_notes=assessment_data.get('assessment_notes', '')
                )
            else:
                raise ValueError("No valid JSON found in assessment response")
                
        except Exception as e:
            self.logger.error(f"Quality assessment failed: {e}")
            # Return default scores if assessment fails
            return QualityMetrics(
                reasoning_depth=5.0,
                tool_usage_accuracy=5.0,
                parameter_validation=5.0,
                error_handling=5.0,
                response_completeness=5.0,
                logical_coherence=5.0,
                overall_score=5.0,
                assessment_notes="Assessment failed, using default scores"
            )
    
    async def _compare_responses(self, question: str, original: str, enhanced: str, tools: str) -> Dict:
        """Compare original and enhanced responses"""
        try:
            prompt = self.prompts.get_comparison_prompt().format(
                question=question,
                original_response=original,
                enhanced_response=enhanced,
                tools=tools
            )
        except KeyError as e:
            self.logger.error(f"对比提示模板格式化错误: {e}")
            # 使用简化的对比提示
            prompt = f"""比较原始回答和改进后回答的质量差异：

问题: {question}
原始回答: {original}
改进后回答: {enhanced}
工具: {tools}

请以JSON格式返回对比结果：
{{
    "reasoning_depth": {{"original_score": 6.0, "enhanced_score": 8.0, "improvement": 2.0}},
    "tool_usage_accuracy": {{"original_score": 7.0, "enhanced_score": 8.5, "improvement": 1.5}},
    "overall_improvement": 1.8,
    "key_improvements": ["更详细的推理过程", "更准确的工具使用"]
}}"""
        
        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are a precise comparison evaluator. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=2000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Extract JSON
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"error": "Failed to parse comparison result"}
                
        except Exception as e:
            self.logger.error(f"Response comparison failed: {e}")
            return {"error": str(e)}
    
    def _needs_refinement(self, critique: str, current_quality: float) -> bool:
        """Determine if refinement is needed based on critique and quality"""
        # If quality is already excellent, no refinement needed
        if current_quality >= 9.0:
            return False
        
        # Check if critique identifies specific issues
        improvement_indicators = [
            "improve", "enhance", "better", "fix", "address", "consider", 
            "missing", "lacking", "insufficient", "unclear", "incomplete"
        ]
        
        critique_lower = critique.lower()
        has_improvements = any(indicator in critique_lower for indicator in improvement_indicators)
        
        return has_improvements and current_quality < self.min_quality_threshold
    
    def _extract_improvements(self, critique: str) -> List[str]:
        """Extract improvement suggestions from critique"""
        improvements = []
        
        # Simple extraction based on common patterns
        lines = critique.split('\n')
        for line in lines:
            line = line.strip()
            if any(word in line.lower() for word in ['suggest', 'improve', 'enhance', 'consider', 'should']):
                if len(line) > 10:  # Avoid short/empty lines
                    improvements.append(line[:100])  # Truncate long lines
        
        return improvements[:5]  # Limit to top 5 improvements
    
    async def batch_refine(self, data_items: List[Dict], batch_size: int = 3) -> List[Dict]:
        """Batch refinement for multiple data items"""
        self.logger.info(f"Starting batch refinement for {len(data_items)} items")
        
        refined_items = []
        
        for i in range(0, len(data_items), batch_size):
            batch = data_items[i:i + batch_size]
            batch_tasks = []
            
            for item in batch:
                # Extract question and response from conversation format
                question = self._extract_question(item.get('conversations', []))
                original_response = self._extract_response(item.get('conversations', []))
                tools = item.get('tools', '')
                
                if question and original_response:
                    task = self.refine_response(question, original_response, tools)
                    batch_tasks.append(task)
            
            # Process batch
            try:
                batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                
                for j, result in enumerate(batch_results):
                    if isinstance(result, tuple):
                        refined_response, history = result
                        
                        # Create enhanced item
                        enhanced_item = batch[j].copy()
                        enhanced_item['conversations'] = self._update_conversation(
                            enhanced_item['conversations'], refined_response
                        )
                        enhanced_item['kimi_k2_metadata'] = {
                            'refinement_iterations': len(history),
                            'final_quality_score': history[-1].quality_scores['overall_score'] if history else 0,
                            'improvements_applied': sum(len(h.improvements) for h in history),
                            'refinement_timestamp': datetime.now().isoformat()
                        }
                        
                        refined_items.append(enhanced_item)
                    else:
                        self.logger.error(f"Refinement failed for item {i+j}: {result}")
                        refined_items.append(batch[j])  # Keep original if refinement fails
                
                self.logger.info(f"Completed batch {i//batch_size + 1}/{(len(data_items)-1)//batch_size + 1}")
                
                # Rate limiting
                if i + batch_size < len(data_items):
                    await asyncio.sleep(30)
                    
            except Exception as e:
                self.logger.error(f"Batch processing failed: {e}")
                refined_items.extend(batch)  # Keep originals if batch fails
        
        return refined_items
    
    def _extract_question(self, conversations: List[Dict]) -> str:
        """Extract user question from conversation"""
        for conv in conversations:
            if conv.get('from') == 'human':
                return conv.get('value', '')
        return ""
    
    def _extract_response(self, conversations: List[Dict]) -> str:
        """Extract AI response from conversation"""
        for conv in conversations:
            if conv.get('from') == 'gpt':
                return conv.get('value', '')
        return ""
    
    def _update_conversation(self, conversations: List[Dict], new_response: str) -> List[Dict]:
        """Update conversation with refined response"""
        updated_conversations = conversations.copy()
        
        for i, conv in enumerate(updated_conversations):
            if conv.get('from') == 'gpt':
                updated_conversations[i] = {
                    'from': 'gpt',
                    'value': new_response
                }
                break
        
        return updated_conversations


async def main():
    """Test the Kimi K2 refiner"""
    refiner = KimiK2Refiner()
    
    # Test with a simple example
    question = "What is the word frequency of 'The quick brown fox jumps over the lazy dog'?"
    original_response = """<think>
I need to use the word_frequency tool to count words.
</think>

<tool_call>
{"name": "word_frequency", "arguments": {"text": "The quick brown fox jumps over the lazy dog"}}
</tool_call>"""
    
    tools = '[{"name": "word_frequency", "description": "Calculates word frequency", "parameters": {"text": {"type": "string"}}}]'
    
    refined_response, history = await refiner.refine_response(question, original_response, tools)
    
    print("=== Refinement Complete ===")
    print(f"Iterations: {len(history)}")
    print(f"Final Quality: {history[-1].quality_scores['overall_score']:.2f}")
    print("\nRefined Response:")
    print(refined_response[:500] + "..." if len(refined_response) > 500 else refined_response)


if __name__ == "__main__":
    asyncio.run(main())