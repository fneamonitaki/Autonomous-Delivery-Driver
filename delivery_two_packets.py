import numpy as np
import random
import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self):
        self.size = 5
        
        # Positions
        self.start = (0, 0)
        self.delivery_points = [(4, 1), (2, 4)]
        self.traffic = (3, 1)
        self.obstacle = (3, 2)

        self.actions = ["UP","DOWN","LEFT","RIGHT","DELIVER","WAIT"]

        self.reset()

    def reset(self):
        self.agent_pos = self.start
        self.d1_done = 0
        self.d2_done = 0
        self.light_state = 0
        self.step_counter = 0
        return self.get_state()

    def get_state(self):
        return (*self.agent_pos, self.d1_done, self.d2_done, self.light_state)

    def update_light(self):
        if self.step_counter > 0 and self.step_counter % 4 == 0:
            self.light_state = 1 - self.light_state


    def step(self, action):
        current_light = self.light_state
        done = False
        reward = -1   # default movement penalty

        x, y = self.agent_pos

        # =====================
        # WAIT ACTION
        # =====================
        if action == "WAIT":
            if self.agent_pos == self.traffic and self.light_state == 1:
                reward = +2   #wait at red
            else:
                reward = -3    #there is no need to wait

        # =====================
        # DELIVER ACTION
        # =====================
        elif action == "DELIVER":
            if self.agent_pos == self.delivery_points[0] and not self.d1_done:
                self.d1_done = 1
                reward = 10

            elif self.agent_pos == self.delivery_points[1] and not self.d2_done:
                self.d2_done = 1
                reward = 10

            else:
                reward = -3   # invalid delivery

        # =====================
        # MOVEMENT ACTIONS
        # =====================
        else:
            if action == "UP":
                x -= 1
            elif action == "DOWN":
                x += 1
            elif action == "LEFT":
                y -= 1
            elif action == "RIGHT":
                y += 1

            # out of bounds
            if (x < 0 or x >= self.size or
                y < 0 or y >= self.size):
                reward = -5
                x, y = self.agent_pos

            # obstacle
            elif (x, y) == self.obstacle:
                reward = -5
                x, y = self.agent_pos

            self.agent_pos = (x, y)

            # traffic penalty
            if self.agent_pos == self.traffic and self.light_state == 1:
                #print("mpika edo")
                reward -= 25

        # =====================
        # FINISH CONDITION
        # =====================
        if self.d1_done and self.d2_done:
            reward += 20
            done = True

        #print("ON TRAFFIC - light:", self.light_state)
        self.step_counter += 1
        self.update_light()

        return self.get_state(), reward, done


    def render(self):
        grid = np.full((self.size,self.size), ".")
        
        grid[self.start] = "W"
        grid[self.delivery_points[0]] = "D"
        grid[self.delivery_points[1]] = "D"
        grid[self.traffic] = "T"
        grid[self.obstacle] = "X"
        
        x,y = self.agent_pos
        grid[x,y] = "A"
        
        print(grid)


actions = ["UP","DOWN","LEFT","RIGHT","DELIVER","WAIT"]
q_table = {}

def get_q_values(state):
    if state not in q_table:
        q_table[state] = np.zeros(len(actions))
    return q_table[state]

def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.choice(actions)
    else:
        return actions[np.argmax(get_q_values(state))]

env = GridWorld()

#statheres metablites gia Q-learning
alpha = 0.1
gamma = 0.9
episodes = 10000
episode_rewards = []

#training loop
for ep in range(episodes):
    state = env.reset()
    done = False
    total_reward = 0 

    while not done:
        epsilon = max(0.05, 0.5 - ep/1000)
        action = choose_action(state,epsilon)
        next_state, reward, done = env.step(action)
        total_reward += reward   # NEW
        
        q_values = get_q_values(state)
        next_q = get_q_values(next_state)
        
        a_idx = actions.index(action)
        
        #Q(s,a)=Q(s,a)+α[r+γmax(Q(s',a'))-Q(s,a)]
        q_values[a_idx] += alpha * (
            reward + gamma * np.max(next_q) - q_values[a_idx]
        )
        
        state = next_state
    episode_rewards.append(total_reward)  # NEW


window = 100
avg = np.convolve(
    episode_rewards,
    np.ones(window)/window,
    mode='valid'
)

plt.plot(avg)
plt.xscale('log')  # make x-axis logarithmic
plt.xlabel("Episode (log scale)")
plt.ylabel("Average Reward")
plt.title("Training Progress (Logarithmic)")
plt.show()


print("\n=== TEST AFTER TRAINING ===\n")

state = env.reset()
done = False
total_reward = 0

while not done:
    env.render()
    
    action = choose_action(state, epsilon=0)  # greedy μόνο
    print("Action:", action)
    
    state, reward, done = env.step(action)
    total_reward += reward
    
    print("Reward:", reward)
    print("State:", state)
    print()

print("Total reward:", total_reward)

