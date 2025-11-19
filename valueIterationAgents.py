import mdp, util
from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
    A ValueIterationAgent takes a Markov decision process (MDP) on initialization 
    and runs value iteration for a given number of iterations using the supplied 
    discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
        Initializes the agent and runs value iteration for the specified number of iterations.
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter()  # Initialize state values to 0
        self.runValueIteration()  # Run value iteration when the agent is initialized

    def runValueIteration(self):
        """
        Perform value iteration for the specified number of iterations.
        """
        # For each iteration, update the value of each state
        for _ in range(self.iterations):
            # Make a copy of the current values to update them
            new_values = self.values.copy()
            for state in self.mdp.getStates():
                if not self.mdp.isTerminal(state):
                    # Compute the maximum Q-value for each action at the current state
                    max_q_value = float('-inf')
                    for action in self.mdp.getPossibleActions(state):
                        q_value = self.computeQValueFromValues(state, action)
                        max_q_value = max(max_q_value, q_value)
                    new_values[state] = max_q_value
            # Update values with the new computed values
            self.values = new_values

    def getValue(self, state):
        """
        Return the value of the state (computed during value iteration).
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
        Compute the Q-value of a state-action pair from the value function.
        The Q-value is the expected sum of rewards starting from the state-action pair.
        """
        q_value = 0
        # Get the transition probabilities and next states for the given state-action pair
        transition_probs = self.mdp.getTransitionStatesAndProbs(state, action)
        for next_state, prob in transition_probs:
            reward = self.mdp.getReward(state, action, next_state)
            q_value += prob * (reward + self.discount * self.values[next_state])
        return q_value

    def computeActionFromValues(self, state):
        """
        Compute the best action according to the value function stored in self.values.
        The action with the highest Q-value for the state is chosen.
        """
        best_action = None
        max_q_value = float('-inf')
        for action in self.mdp.getPossibleActions(state):
            q_value = self.computeQValueFromValues(state, action)
            if q_value > max_q_value:
                max_q_value = q_value
                best_action = action
        return best_action

    def getPolicy(self, state):
        """
        Return the policy (the best action) for the state.
        """
        return self.computeActionFromValues(state)

    def getAction(self, state):
        """
        Return the policy at the state (no exploration).
        """
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        """
        Return the Q-value for a state-action pair.
        """
        return self.computeQValueFromValues(state, action)

class AsynchronousValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        An AsynchronousValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs cyclic value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 1000):
        """
          Your cyclic value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy. Each iteration
          updates the value of only one state, which cycles through
          the states list. If the chosen state is terminal, nothing
          happens in that iteration.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state)
              mdp.isTerminal(state)
        """
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        "*** YOUR CODE HERE ***"

class PrioritizedSweepingValueIterationAgent(AsynchronousValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        "*** YOUR CODE HERE ***"

