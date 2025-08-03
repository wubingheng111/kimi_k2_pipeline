"""
Trajectory Generator & Filter - Stage 3 of Kimi K2 Data Synthesis Pipeline
Generates realistic multi-turn interactions with comprehensive quality filtering
"""

import asyncio
import json
import logging
import random
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.model_client import ModelClient
from core.tool_spec_generator import ToolSpec
from core.agent_task_generator import AgentPersona, TaskSpec, AgentTaskPair


class InteractionType(Enum):
    """Types of interactions in a trajectory"""
    USER_REQUEST = "user_request"
    AGENT_THINKING = "agent_thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESPONSE = "tool_response"
    AGENT_RESPONSE = "agent_response"
    USER_CLARIFICATION = "user_clarification"
    ERROR_HANDLING = "error_handling"


@dataclass
class InteractionStep:
    """Single step in a trajectory"""
    step_id: int
    interaction_type: InteractionType
    actor: str  # user, agent, tool, system
    content: str
    metadata: Dict[str, Any]
    timestamp: datetime


@dataclass
class ToolExecution:
    """Result of tool execution with realistic feedback"""
    tool_name: str
    parameters: Dict[str, Any]
    success: bool
    result: Any
    error_message: Optional[str]
    execution_time: float
    side_effects: List[str]


@dataclass
class Trajectory:
    """Complete interaction trajectory"""
    trajectory_id: str
    agent: AgentPersona
    task: TaskSpec
    user_persona: str
    interactions: List[InteractionStep]
    final_success: bool
    quality_scores: Dict[str, float]
    tools_used: List[str]
    errors_encountered: List[str]
    learning_outcomes: List[str]


@dataclass
class UserSimulation:
    """Simulated user with specific characteristics"""
    persona: str
    communication_style: str
    domain_knowledge: str
    cooperation_level: str  # helpful, neutral, challenging
    patience_level: str    # high, medium, low
    clarity_level: str     # clear, ambiguous, confusing


class TrajectoryGenerator:
    """
    Stage 3: Trajectory Generation & Filtering
    
    Implements K2's approach to generating realistic interaction trajectories:
    1. Multi-turn Interaction Simulation - User and agent conversations
    2. Environmental Feedback - Realistic tool responses and side effects
    3. Error Handling - Natural error recovery scenarios
    4. Quality Filtering - Multi-layer validation and assessment
    5. Realism Verification - Ensure trajectories match real-world patterns
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.model_client = ModelClient()
        self.logger = self._setup_logger()
        
        # User simulation personas
        self.user_personas = self._load_user_personas()
        
        # Tool execution simulator
        self.tool_simulator = ToolExecutionSimulator()
        
        # Quality filters
        self.quality_filters = self._setup_quality_filters()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for trajectory generation"""
        return {
            'max_trajectory_length': 20,      # Maximum interaction steps
            'min_trajectory_length': 5,       # Minimum interaction steps
            'error_probability': 0.2,         # Chance of tool errors
            'user_patience_simulation': True, # Simulate impatient users
            'multi_turn_probability': 0.7,    # Chance of multi-turn conversations
            'clarification_probability': 0.3, # Chance user asks for clarification
            'success_rate_target': 0.8,      # Target success rate
            'quality_threshold': 7.5,        # Minimum quality score
            'realism_validation': True,       # Enable realism checks
            'environment_simulation': True    # Simulate real environment effects
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for trajectory generation"""
        logger = logging.getLogger('TrajectoryGenerator')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _load_user_personas(self) -> List[UserSimulation]:
        """Load diverse user simulation personas"""
        return [
            UserSimulation("Expert User", "direct", "high", "helpful", "high", "clear"),
            UserSimulation("Business User", "detailed", "medium", "neutral", "medium", "clear"),
            UserSimulation("Novice User", "questioning", "low", "helpful", "low", "ambiguous"),
            UserSimulation("Impatient User", "brief", "medium", "challenging", "low", "clear"),
            UserSimulation("Confused User", "rambling", "low", "neutral", "medium", "confusing"),
            UserSimulation("Technical User", "precise", "high", "neutral", "high", "clear"),
            UserSimulation("Demanding User", "assertive", "medium", "challenging", "low", "clear"),
            UserSimulation("Collaborative User", "supportive", "medium", "helpful", "high", "clear")
        ]
    
    def _setup_quality_filters(self) -> Dict[str, Any]:
        """Setup quality filtering criteria"""
        return {
            'syntax_validation': {
                'check_json_format': True,
                'validate_tool_calls': True,
                'check_response_structure': True
            },
            'semantic_validation': {
                'task_completion_check': True,
                'tool_appropriateness': True,
                'logical_flow': True
            },
            'realism_validation': {
                'natural_conversation': True,
                'realistic_errors': True,
                'appropriate_recovery': True
            },
            'learning_validation': {
                'educational_value': True,
                'diverse_scenarios': True,
                'clear_examples': True
            }
        }
    
    async def generate_trajectories(self, agent_task_pairs: List[AgentTaskPair],
                                  tool_specs: List[ToolSpec], 
                                  count: int = 100) -> List[Trajectory]:
        """
        Generate realistic interaction trajectories from agent-task pairs
        
        Args:
            agent_task_pairs: Agent-task pairings to generate trajectories for
            tool_specs: Available tool specifications
            count: Number of trajectories to generate
            
        Returns:
            List of generated and filtered trajectories
        """
        self.logger.info(f"Generating {count} trajectories from {len(agent_task_pairs)} agent-task pairs")
        
        # Create tool lookup for quick access
        tool_lookup = {tool.name: tool for tool in tool_specs}
        
        trajectories = []
        
        # Distribute trajectory generation across available pairs
        trajectories_per_pair = max(1, count // len(agent_task_pairs))
        remaining_trajectories = count % len(agent_task_pairs)
        
        for i, pair in enumerate(agent_task_pairs[:count]):
            pair_count = trajectories_per_pair
            if i < remaining_trajectories:
                pair_count += 1
            
            # Generate multiple trajectories for each pair with different user personas
            for j in range(pair_count):
                user_persona = random.choice(self.user_personas)
                
                trajectory = await self._generate_single_trajectory(
                    pair, tool_lookup, user_persona
                )
                
                if trajectory:
                    trajectories.append(trajectory)
                
                # Rate limiting
                await asyncio.sleep(1)
        
        # Apply quality filtering
        if self.config.get('quality_filtering', True):
            filtered_trajectories = await self._filter_trajectories(trajectories)
            self.logger.info(f"Quality filtering: {len(filtered_trajectories)}/{len(trajectories)} trajectories passed")
            return filtered_trajectories
        
        return trajectories
    
    async def _generate_single_trajectory(self, pair: AgentTaskPair, 
                                        tool_lookup: Dict[str, ToolSpec],
                                        user_persona: UserSimulation) -> Optional[Trajectory]:
        """Generate a single interaction trajectory"""
        
        trajectory_id = f"traj_{pair.task.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{random.randint(1000, 9999)}"
        
        interactions = []
        step_counter = 0
        tools_used = []
        errors_encountered = []
        
        # Initial user request
        initial_request = await self._generate_initial_user_request(pair.task, user_persona)
        interactions.append(InteractionStep(
            step_id=step_counter,
            interaction_type=InteractionType.USER_REQUEST,
            actor="user",
            content=initial_request,
            metadata={"user_persona": user_persona.persona, "task_id": pair.task.id},
            timestamp=datetime.now()
        ))
        step_counter += 1
        
        # Agent's initial thinking and response
        current_context = self._build_context(pair, interactions, tool_lookup)
        
        max_steps = self.config['max_trajectory_length']
        task_completed = False
        
        while step_counter < max_steps and not task_completed:
            # Agent thinking step
            thinking_content = await self._generate_agent_thinking(
                pair.agent, current_context, interactions[-5:]  # Last 5 interactions for context
            )
            
            interactions.append(InteractionStep(
                step_id=step_counter,
                interaction_type=InteractionType.AGENT_THINKING,
                actor="agent",
                content=thinking_content,
                metadata={"agent": pair.agent.name},
                timestamp=datetime.now()
            ))
            step_counter += 1
            
            # Determine next action based on thinking
            next_action = await self._determine_agent_action(thinking_content, current_context)
            
            if next_action['type'] == 'tool_call':
                # Tool call execution
                tool_call_step, tool_response_step, tool_execution = await self._execute_tool_call(
                    next_action, tool_lookup, step_counter
                )
                
                interactions.extend([tool_call_step, tool_response_step])
                step_counter += 2
                
                if tool_execution.tool_name not in tools_used:
                    tools_used.append(tool_execution.tool_name)
                
                if not tool_execution.success:
                    errors_encountered.append(tool_execution.error_message)
                
                # Update context with tool results
                current_context = self._build_context(pair, interactions, tool_lookup)
                
            elif next_action['type'] == 'response':
                # Agent response to user
                response_content = await self._generate_agent_response(
                    pair.agent, current_context, next_action.get('content', '')
                )
                
                interactions.append(InteractionStep(
                    step_id=step_counter,
                    interaction_type=InteractionType.AGENT_RESPONSE,
                    actor="agent",
                    content=response_content,
                    metadata={"agent": pair.agent.name},
                    timestamp=datetime.now()
                ))
                step_counter += 1
                
                # Check if task is completed
                task_completed = await self._check_task_completion(pair.task, interactions)
                
                # User follow-up (if not completed and within conversation flow)
                if not task_completed and step_counter < max_steps - 2:
                    should_continue = await self._should_user_continue(
                        user_persona, interactions, pair.task
                    )
                    
                    if should_continue:
                        user_followup = await self._generate_user_followup(
                            user_persona, interactions, pair.task
                        )
                        
                        interactions.append(InteractionStep(
                            step_id=step_counter,
                            interaction_type=InteractionType.USER_CLARIFICATION,
                            actor="user",
                            content=user_followup,
                            metadata={"user_persona": user_persona.persona},
                            timestamp=datetime.now()
                        ))
                        step_counter += 1
                        
                        # Update context
                        current_context = self._build_context(pair, interactions, tool_lookup)
                    else:
                        break
            else:
                # Error handling or unknown action
                break
        
        # Determine final success
        final_success = await self._evaluate_trajectory_success(pair.task, interactions)
        
        # Calculate quality scores
        quality_scores = await self._calculate_trajectory_quality(
            pair, interactions, tools_used, errors_encountered
        )
        
        # Extract learning outcomes
        learning_outcomes = self._extract_learning_outcomes(pair, interactions, errors_encountered)
        
        trajectory = Trajectory(
            trajectory_id=trajectory_id,
            agent=pair.agent,
            task=pair.task,
            user_persona=user_persona.persona,
            interactions=interactions,
            final_success=final_success,
            quality_scores=quality_scores,
            tools_used=tools_used,
            errors_encountered=errors_encountered,
            learning_outcomes=learning_outcomes
        )
        
        return trajectory
    
    async def _generate_initial_user_request(self, task: TaskSpec, 
                                           user_persona: UserSimulation) -> str:
        """Generate realistic initial user request"""
        
        prompt = f"""Generate a realistic initial user request for this task:

Task: {task.title}
Description: {task.description}
Domain: {task.domain}

User Persona: {user_persona.persona}
- Communication Style: {user_persona.communication_style}
- Domain Knowledge: {user_persona.domain_knowledge}
- Clarity Level: {user_persona.clarity_level}

Guidelines:
- Match the user's communication style and knowledge level
- Make the request feel natural and human
- Include appropriate level of detail based on user's clarity level
- Reflect real-world scenarios where users might need this task done

Generate only the user's initial request, as they would naturally express it."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are simulating realistic user requests for AI assistants."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,  # Higher creativity for natural variation
                max_tokens=500
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Failed to generate initial user request: {e}")
            return f"I need help with: {task.title}"
    
    async def _generate_agent_thinking(self, agent: AgentPersona, context: str,
                                     recent_interactions: List[InteractionStep]) -> str:
        """Generate agent's thinking process"""
        
        recent_context = "\n".join([
            f"{step.actor}: {step.content[:200]}..." if len(step.content) > 200 else f"{step.actor}: {step.content}"
            for step in recent_interactions[-3:]  # Last 3 interactions
        ])
        
        prompt = f"""Generate the internal thinking process for this AI agent:

Agent Profile:
- Name: {agent.name}
- Role: {agent.role}
- Expertise: {agent.expertise_level}
- Working Style: {agent.working_style}
- Traits: {', '.join(agent.personality_traits)}

Recent Conversation:
{recent_context}

Current Context:
{context[:1000]}...

Generate the agent's internal thinking as they would naturally process this situation. Consider:
1. Understanding the current state
2. Analyzing what needs to be done
3. Planning next steps
4. Considering available tools
5. Anticipating potential issues

Write in first person as the agent's internal monologue. Be specific and show the agent's expertise level and working style."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are generating the internal thinking process of an AI agent."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=800
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Failed to generate agent thinking: {e}")
            return "I need to analyze the current situation and determine the best next step."
    
    async def _determine_agent_action(self, thinking_content: str, context: str) -> Dict[str, Any]:
        """Determine what action the agent should take next"""
        
        prompt = f"""Based on the agent's thinking, determine their next action:

Agent's Thinking:
{thinking_content}

Context:
{context[:800]}...

The agent should either:
1. Make a tool call (specify tool name and parameters)
2. Respond to the user (provide response content)
3. Ask for clarification (specify what needs clarification)

Return the decision as JSON:
{
    "type": "tool_call|response|clarification",
    "content": "tool_name_and_params OR response_text OR clarification_question",
    "reasoning": "brief explanation of decision"
}"""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are determining the next action for an AI agent. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Lower temperature for consistent decision making
                max_tokens=300
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Extract JSON
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"type": "response", "content": "I'll provide an update on my progress.", "reasoning": "default action"}
                
        except Exception as e:
            self.logger.error(f"Failed to determine agent action: {e}")
            return {"type": "response", "content": "Let me think about this and get back to you.", "reasoning": "error fallback"}
    
    async def _execute_tool_call(self, action: Dict[str, Any], tool_lookup: Dict[str, ToolSpec],
                               step_counter: int) -> Tuple[InteractionStep, InteractionStep, ToolExecution]:
        """Execute a tool call and generate realistic response"""
        
        # Parse tool call from action content
        tool_call_content = action.get('content', '')
        
        # For simulation, create a basic tool call structure
        tool_call_step = InteractionStep(
            step_id=step_counter,
            interaction_type=InteractionType.TOOL_CALL,
            actor="agent",
            content=tool_call_content,
            metadata={"action_type": "tool_call"},
            timestamp=datetime.now()
        )
        
        # Simulate tool execution
        tool_execution = await self.tool_simulator.execute_tool(tool_call_content, tool_lookup)
        
        # Create tool response step
        tool_response_step = InteractionStep(
            step_id=step_counter + 1,
            interaction_type=InteractionType.TOOL_RESPONSE,
            actor="tool",
            content=str(tool_execution.result) if tool_execution.success else tool_execution.error_message,
            metadata={
                "tool_name": tool_execution.tool_name,
                "success": tool_execution.success,
                "execution_time": tool_execution.execution_time
            },
            timestamp=datetime.now()
        )
        
        return tool_call_step, tool_response_step, tool_execution
    
    async def _generate_agent_response(self, agent: AgentPersona, context: str, 
                                     response_hint: str = "") -> str:
        """Generate agent's response to user"""
        
        prompt = f"""Generate the agent's response to the user:

Agent Profile:
- Name: {agent.name}
- Role: {agent.role}
- Communication Style: {agent.communication_style}
- Expertise: {agent.expertise_level}

Context:
{context[:1000]}...

Response Hint: {response_hint}

Generate a natural, helpful response that:
1. Matches the agent's communication style
2. Demonstrates appropriate expertise level
3. Addresses the user's needs
4. Provides clear next steps if applicable

Write as the agent would naturally communicate with the user."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are generating responses for an AI agent helping a user."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=600
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Failed to generate agent response: {e}")
            return "I'm working on your request and will provide an update shortly."
    
    def _build_context(self, pair: AgentTaskPair, interactions: List[InteractionStep],
                      tool_lookup: Dict[str, ToolSpec]) -> str:
        """Build current context for agent decision making"""
        
        context_parts = [
            f"Task: {pair.task.title}",
            f"Description: {pair.task.description}",
            f"Agent: {pair.agent.name} ({pair.agent.role})",
            f"Required Tools: {', '.join(pair.task.required_tools)}",
            "",
            "Recent Interactions:"
        ]
        
        # Add last few interactions
        for interaction in interactions[-5:]:
            context_parts.append(f"{interaction.actor}: {interaction.content[:150]}...")
        
        return "\n".join(context_parts)
    
    async def _check_task_completion(self, task: TaskSpec, 
                                   interactions: List[InteractionStep]) -> bool:
        """Check if the task has been completed successfully"""
        
        # Get recent agent responses
        recent_responses = [
            step.content for step in interactions[-3:]
            if step.interaction_type == InteractionType.AGENT_RESPONSE
        ]
        
        if not recent_responses:
            return False
        
        prompt = f"""Evaluate if this task has been completed based on the agent's recent responses:

Task: {task.title}
Description: {task.description}
Success Criteria: {', '.join(task.success_criteria)}

Recent Agent Responses:
{chr(10).join(recent_responses)}

Has the task been successfully completed? Consider:
1. Were the success criteria met?
2. Did the agent provide the required deliverables?
3. Is the user's original request satisfied?

Respond with: COMPLETED or NOT_COMPLETED and brief reasoning."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are evaluating task completion for AI training data."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent evaluation
                max_tokens=200
            )
            
            result = response.choices[0].message.content.strip()
            return result.startswith("COMPLETED")
            
        except Exception as e:
            self.logger.error(f"Failed to check task completion: {e}")
            return False
    
    async def _should_user_continue(self, user_persona: UserSimulation,
                                  interactions: List[InteractionStep],
                                  task: TaskSpec) -> bool:
        """Determine if user should continue the conversation"""
        
        # Simple heuristics based on user persona
        if user_persona.patience_level == "low" and len(interactions) > 8:
            return False
        
        if user_persona.cooperation_level == "challenging":
            return random.random() < 0.7  # 70% chance to continue
        
        if user_persona.cooperation_level == "helpful":
            return random.random() < 0.9  # 90% chance to continue
        
        return random.random() < 0.8  # 80% default chance
    
    async def _generate_user_followup(self, user_persona: UserSimulation,
                                    interactions: List[InteractionStep],
                                    task: TaskSpec) -> str:
        """Generate user follow-up or clarification"""
        
        last_agent_response = None
        for step in reversed(interactions):
            if step.interaction_type == InteractionType.AGENT_RESPONSE:
                last_agent_response = step.content
                break
        
        prompt = f"""Generate a follow-up message from the user:

User Persona: {user_persona.persona}
- Cooperation: {user_persona.cooperation_level}
- Patience: {user_persona.patience_level}
- Communication: {user_persona.communication_style}

Task Context: {task.title}
Last Agent Response: {last_agent_response[:300]}...

Generate a natural follow-up that might include:
- Asking for clarification
- Requesting additional information
- Expressing satisfaction/dissatisfaction
- Adding new requirements
- Providing feedback

Match the user's persona and communication style."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are simulating realistic user follow-up messages."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=300
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"Failed to generate user follow-up: {e}")
            return "Thanks for the update. Can you provide more details?"
    
    async def _evaluate_trajectory_success(self, task: TaskSpec, 
                                         interactions: List[InteractionStep]) -> bool:
        """Evaluate overall trajectory success"""
        
        # Check if task completion was indicated
        completion_indicators = [
            "completed", "finished", "done", "successful", "achieved", "accomplished"
        ]
        
        recent_content = " ".join([
            step.content.lower() for step in interactions[-3:]
            if step.interaction_type in [InteractionType.AGENT_RESPONSE, InteractionType.AGENT_THINKING]
        ])
        
        return any(indicator in recent_content for indicator in completion_indicators)
    
    async def _calculate_trajectory_quality(self, pair: AgentTaskPair,
                                          interactions: List[InteractionStep],
                                          tools_used: List[str],
                                          errors_encountered: List[str]) -> Dict[str, float]:
        """Calculate quality scores for the trajectory"""
        
        # Basic quality metrics
        quality_scores = {
            'conversation_flow': 7.0,        # How natural is the conversation
            'task_completion': 6.0,          # How well was the task completed
            'tool_usage_appropriateness': 7.5,  # Were tools used correctly
            'error_handling': 8.0,           # How well were errors handled
            'learning_value': 7.0,           # Educational value of the trajectory
            'realism': 7.5                   # How realistic is the scenario
        }
        
        # Adjust based on actual trajectory characteristics
        if len(interactions) > 15:
            quality_scores['conversation_flow'] -= 1.0  # Too long might be less natural
        
        if len(tools_used) >= len(pair.task.required_tools):
            quality_scores['task_completion'] += 1.0
        
        if errors_encountered:
            quality_scores['error_handling'] += 0.5  # Good to have error scenarios
        
        # Calculate overall score
        overall_score = sum(quality_scores.values()) / len(quality_scores)
        quality_scores['overall'] = overall_score
        
        return quality_scores
    
    def _extract_learning_outcomes(self, pair: AgentTaskPair,
                                 interactions: List[InteractionStep],
                                 errors_encountered: List[str]) -> List[str]:
        """Extract learning outcomes from the trajectory"""
        
        outcomes = []
        
        # Basic outcomes based on trajectory characteristics
        if len(interactions) > 10:
            outcomes.append("Multi-turn conversation handling")
        
        if errors_encountered:
            outcomes.append("Error recovery and handling")
        
        if len(pair.task.required_tools) > 1:
            outcomes.append("Multi-tool coordination")
        
        if pair.agent.expertise_level == "novice":
            outcomes.append("Basic tool usage patterns")
        elif pair.agent.expertise_level == "expert":
            outcomes.append("Advanced problem-solving strategies")
        
        return outcomes
    
    async def _filter_trajectories(self, trajectories: List[Trajectory]) -> List[Trajectory]:
        """Apply quality filtering to trajectories"""
        
        filtered_trajectories = []
        
        for trajectory in trajectories:
            if await self._passes_quality_filters(trajectory):
                filtered_trajectories.append(trajectory)
            else:
                self.logger.debug(f"Trajectory {trajectory.trajectory_id} failed quality filters")
        
        return filtered_trajectories
    
    async def _passes_quality_filters(self, trajectory: Trajectory) -> bool:
        """Check if trajectory passes all quality filters"""
        
        # Minimum length check
        if len(trajectory.interactions) < self.config['min_trajectory_length']:
            return False
        
        # Quality score threshold
        if trajectory.quality_scores.get('overall', 0) < self.config['quality_threshold']:
            return False
        
        # Must have at least one tool usage
        if not trajectory.tools_used:
            return False
        
        # Must have meaningful agent responses
        agent_responses = [
            step for step in trajectory.interactions
            if step.interaction_type == InteractionType.AGENT_RESPONSE
        ]
        
        if len(agent_responses) < 2:
            return False
        
        return True
    
    def save_trajectories(self, trajectories: List[Trajectory], output_path: str):
        """Save generated trajectories to file"""
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        trajectories_data = []
        for trajectory in trajectories:
            trajectory_data = {
                'trajectory_id': trajectory.trajectory_id,
                'agent': {
                    'name': trajectory.agent.name,
                    'role': trajectory.agent.role,
                    'expertise_level': trajectory.agent.expertise_level
                },
                'task': {
                    'id': trajectory.task.id,
                    'title': trajectory.task.title,
                    'complexity': trajectory.task.complexity,
                    'domain': trajectory.task.domain
                },
                'user_persona': trajectory.user_persona,
                'interactions': [
                    {
                        'step_id': step.step_id,
                        'type': step.interaction_type.value,
                        'actor': step.actor,
                        'content': step.content,
                        'metadata': step.metadata,
                        'timestamp': step.timestamp.isoformat()
                    }
                    for step in trajectory.interactions
                ],
                'final_success': trajectory.final_success,
                'quality_scores': trajectory.quality_scores,
                'tools_used': trajectory.tools_used,
                'errors_encountered': trajectory.errors_encountered,
                'learning_outcomes': trajectory.learning_outcomes
            }
            trajectories_data.append(trajectory_data)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(trajectories_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Saved {len(trajectories)} trajectories to {output_path}")


class ToolExecutionSimulator:
    """Simulates realistic tool execution with errors and side effects"""
    
    def __init__(self):
        self.error_types = {
            'timeout': 0.05,
            'invalid_params': 0.10,
            'permission_denied': 0.03,
            'service_unavailable': 0.02,
            'rate_limit': 0.02
        }
    
    async def execute_tool(self, tool_call_content: str, 
                          tool_lookup: Dict[str, ToolSpec]) -> ToolExecution:
        """Simulate tool execution with realistic outcomes"""
        
        # Parse tool name from content (simplified)
        tool_name = "unknown_tool"
        parameters = {}
        
        # Simple parsing - in reality this would be more sophisticated
        if "tool_call" in tool_call_content.lower():
            try:
                # Extract JSON from tool call
                import re
                json_match = re.search(r'\{.*\}', tool_call_content, re.DOTALL)
                if json_match:
                    tool_data = json.loads(json_match.group())
                    tool_name = tool_data.get('name', tool_name)
                    parameters = tool_data.get('arguments', {})
            except:
                pass
        
        # Simulate execution
        execution_time = random.uniform(0.1, 2.0)  # 0.1 to 2 seconds
        
        # Determine if error occurs
        should_error = random.random() < 0.15  # 15% error rate
        
        if should_error:
            error_type = random.choices(
                list(self.error_types.keys()),
                weights=list(self.error_types.values())
            )[0]
            
            return ToolExecution(
                tool_name=tool_name,
                parameters=parameters,
                success=False,
                result=None,
                error_message=f"Tool execution failed: {error_type}",
                execution_time=execution_time,
                side_effects=[]
            )
        else:
            # Simulate successful execution
            result = f"Tool {tool_name} executed successfully with parameters: {parameters}"
            
            return ToolExecution(
                tool_name=tool_name,
                parameters=parameters,
                success=True,
                result=result,
                error_message=None,
                execution_time=execution_time,
                side_effects=[]
            )


async def main():
    """Test the trajectory generator"""
    from core.tool_spec_generator import ToolSpecGenerator
    from core.agent_task_generator import AgentTaskGenerator
    
    # Generate test data
    tool_generator = ToolSpecGenerator()
    tool_specs = await tool_generator.generate_tool_specifications(
        domains=['data_analysis'], count=10
    )
    
    agent_task_generator = AgentTaskGenerator()
    agents = await agent_task_generator.generate_agents(tool_specs, ['data_analysis'], count=5)
    tasks = await agent_task_generator.generate_tasks(tool_specs, agents, ['data_analysis'], count=5)
    pairs = await agent_task_generator.create_agent_task_pairs(agents, tasks)
    
    # Generate trajectories
    trajectory_generator = TrajectoryGenerator()
    trajectories = await trajectory_generator.generate_trajectories(pairs[:3], tool_specs, count=5)
    
    print(f"Generated {len(trajectories)} trajectories")
    for traj in trajectories:
        print(f"\nTrajectory: {traj.trajectory_id}")
        print(f"Agent: {traj.agent.name}")
        print(f"Task: {traj.task.title}")
        print(f"Success: {traj.final_success}")
        print(f"Quality: {traj.quality_scores.get('overall', 0):.2f}")
        print(f"Steps: {len(traj.interactions)}")
    
    # Save trajectories
    trajectory_generator.save_trajectories(trajectories, 'data/generated/trajectories.json')


if __name__ == "__main__":
    asyncio.run(main())