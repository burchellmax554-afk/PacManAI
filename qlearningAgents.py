# ------------------
# Licensing Information:
# You are free to use or extend these projects for educational purposes provided that (1) you do not distribute or publish solutions, (2) you retain this notice, and (3) you provide clear attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and Pieter Abbeel (pabbeel@cs.berkeley.edu).

from game import *  # Import game-related functions and classes (e.g., state, actions)
from learningAgents import ReinforcementAgent  # Import the ReinforcementAgent class
from featureExtractors import *  # Import feature extractors (needed for ApproximateQAgent)

import random, util, math  # Import utility functions (random, util.Counter, math)

class QLearningAgent(ReinforcementAgent):
    """
      Q-Learning Agent

      Functions you should fill in:
        - computeValueFromQValues
        - computeActionFromQValues
        - getQValue
        - getAction
        - update

      Instance variables you have access to:
        - self.epsilon (exploration prob)
        - self.alpha (learning rate)
        - self.discount (discount rate)
    """

    def __init__(self, **args):
        """
        Initializes QLearningAgent by calling parent constructor and initializing Q-values.
        """
        ReinforcementAgent.__init__(self, **args)  # Initialize the parent class (ReinforcementAgent)
        self.Qvalues = util.Counter()  # Initialize Q-values as an empty counter

    def getQValue(self, state, action):
        """
        Returns Q-value for a given state-action pair.
        """
        return self.Qvalues[(state, action)]  # Return Q-value for (state, action)

    def computeValueFromQValues(self, state):
        """
        Returns the maximum Q-value over all legal actions in the given state.
        """
        legalActions = self.getLegalActions(state)
        if len(legalActions) == 0:
            return 0.0  # No legal actions (e.g., at a terminal state), return 0.0
        return max(self.getQValue(state, action) for action in legalActions)  # Return max Q-value

    def computeActionFromQValues(self, state):
        """
        Computes the best action to take in a state based on the Q-values.
        """
        legalActions = self.getLegalActions(state)
        if len(legalActions) == 0:
            return None  # No legal actions (e.g., at a terminal state)
        best_action = None
        max_q_value = float('-inf')  # Start with a very low value
        for action in legalActions:
            q_value = self.getQValue(state, action)
            if q_value > max_q_value:
                best_action = action
                max_q_value = q_value
        return best_action  # Return the best action with the highest Q-value

    def getAction(self, state):
        """
        Decides the next action to take in the current state.
        With probability self.epsilon, it explores (random action).
        Otherwise, it exploits the current policy (best action based on Q-values).
        """
        legalActions = self.getLegalActions(state)
        if len(legalActions) == 0:
            return None  # No legal actions (e.g., at a terminal state)

        if random.random() < self.epsilon:  # Exploration with probability epsilon
            return random.choice(legalActions)  # Randomly pick an action
        else:
            return self.computeActionFromQValues(state)  # Exploit the best action based on Q-values

    def update(self, state, action, nextState, reward):
        """
        Updates the Q-value for the given state-action pair based on the observed reward and next state.
        Applies the Q-learning update rule.
        """
        future_value = self.computeValueFromQValues(nextState)  # Max Q-value from the next state
        sample = reward + self.discount * future_value  # Total reward + discounted future value
        current_q_value = self.getQValue(state, action)
        # Apply Q-learning update formula
        self.Qvalues[(state, action)] = current_q_value + self.alpha * (sample - current_q_value)

    def getPolicy(self, state):
        """
        Returns the best action to take in the given state based on the current Q-values.
        """
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        """
        Returns the maximum Q-value for the given state.
        """
        return self.computeValueFromQValues(state)


class PacmanQAgent(QLearningAgent):
    """
    Same as QLearningAgent, but with different default parameters specific to Pacman.
    """
    def __init__(self, epsilon=0.05, gamma=0.8, alpha=0.2, numTraining=0, **args):
        """
        Initializes the PacmanQAgent with custom parameters.
        """
        args['epsilon'] = epsilon
        args['gamma'] = gamma
        args['alpha'] = alpha
        args['numTraining'] = numTraining
        self.index = 0  # This is always Pacman
        QLearningAgent.__init__(self, **args)  # Initialize the parent class

    def getAction(self, state, legalActions):
        """
        Compute the action to take in the current state.
        With probability self.epsilon, we should take a random action
    and take the best policy action otherwise.
        """
        legalActions = self.getLegalActions(state)  # Get the legal actions from the environment
        if len(legalActions) == 0:
            return None  # No legal actions (e.g., terminal state)

        # Exploration vs. exploitation: pick a random action with probability epsilon
        if random.random() < self.epsilon:
            return random.choice(legalActions)  # Exploration: random action
        else:
            return self.computeActionFromQValues(state)  # Exploitation: best action based on Q-values



class ApproximateQAgent(PacmanQAgent):
    """
    Approximate Q-Learning Agent (uses features instead of Q-values)
    """
    def __init__(self, extractor='IdentityExtractor', **args):
        """
        Initializes Approximate Q-agent with the given feature extractor.
        """
        self.featExtractor = util.lookup(extractor, globals())()  # Lookup and instantiate feature extractor
        PacmanQAgent.__init__(self, **args)
        self.weights = util.Counter()  # Initialize weights for the approximate Q-values

    def getWeights(self):
        """
        Returns the weights used for approximating Q-values.
        """
        return self.weights

    def getQValue(self, state, action):
        """
        Returns the Q-value for a given state-action pair.
        Approximated as the dot product of the feature vector and weights.
        """
        features = self.featExtractor.getFeatures(state, action)  # Get the feature vector for the state-action pair
        return features * self.weights  # Dot product of features and weights

    def update(self, state, action, nextState, reward):
        """
        Updates the weights based on the observed reward and next state.
        Implements approximate Q-learning.
        """
        features = self.featExtractor.getFeatures(state, action)
        future_value = self.computeValueFromQValues(nextState)  # Max Q-value from the next state
        sample = reward + self.discount * future_value  # Total reward + discounted future value
        current_q_value = features * self.weights  # Current approximate Q-value

        # Update weights using the approximate Q-learning update rule
        for feature in features:
            self.weights[feature] += self.alpha * (sample - current_q_value) * features[feature]

    def final(self, state):
        """
        Called at the end of each game.
        """
        # Call the super-class final method
        PacmanQAgent.final(self, state)

        # did we finish training?
        if self.episodesSoFar == self.numTraining:
            # you might want to print your weights here for debugging
            "*** YOUR CODE HERE ***"
            pass

