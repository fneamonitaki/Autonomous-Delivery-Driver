import numpy as np
import random
import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self):
        self.size = 5
        
        #start position
        self.start = (0, 0)
        #actions
        self.actions = ["UP","DOWN","LEFT","RIGHT","DELIVER","WAIT"]
        #reset positions
        self.reset()

    #function for the prefixed world
    def standard_world(self):
        self.delivery_points = [(4, 1), (2, 4)]
        self.traffic = (3, 1)
        self.obstacle = (3, 2)

    #function for random generated world
    def randomize_world(self):
        cells = [(i, j) for i in range(self.size) for j in range(self.size)]

        #remove start position from the remaining available spots
        available = [c for c in cells if c != self.start]

        #remove obstale fromt the available
        self.obstacle = random.choice(available)
        available.remove(self.obstacle)

        #remove traffic light as well from the available list
        self.traffic = random.choice(available)
        available.remove(self.traffic)

        #delivery points cannot overlap anything
        self.delivery_points = random.sample(available, 2)

    #functions for resseting all the spots
    def reset(self):
        self.agent_pos = self.start
        self.d1_done = 0
        self.d2_done = 0
        self.light_state = 0
        self.step_counter = 0
        return self.get_state()

    def get_state(self):
        return (*self.agent_pos, self.d1_done, self.d2_done, self.light_state)

    #switch betwwen green and red light every 4 steps that the agent makes
    def update_light(self):
        if self.step_counter > 0 and self.step_counter % 4 == 0:
            self.light_state = 1 - self.light_state

    #function for reward shaping and actions
    def step(self, action):
        done = False
        reward = -1   #default movement penalty
        x, y = self.agent_pos

        #WAIT ACTION(the reward in this actions can be changed
        #from +2 to -1 considering the desired behavior)
        if action == "WAIT":
            if self.agent_pos == self.traffic and self.light_state == 1:
                reward = +2   #CHANGE THIS
            else:
                reward = -3    #there is no need to wait

        #DELIVER ACTION
        elif action == "DELIVER":
            if self.agent_pos == self.delivery_points[0] and not self.d1_done:
                self.d1_done = 1
                reward = 10

            elif self.agent_pos == self.delivery_points[1] and not self.d2_done:
                self.d2_done = 1
                reward = 10

            else:
                reward = -3   #invalid delivery

        #MOVEMENT ACTIONS
        else:
            if action == "UP":
                x -= 1
            elif action == "DOWN":
                x += 1
            elif action == "LEFT":
                y -= 1
            elif action == "RIGHT":
                y += 1

            #out of bounds
            if (x < 0 or x >= self.size or
                y < 0 or y >= self.size):
                reward = -5
                x, y = self.agent_pos

            #obstacle
            elif (x, y) == self.obstacle:
                reward = -5
                x, y = self.agent_pos

            self.agent_pos = (x, y)

            #traffic penalty
            if self.agent_pos == self.traffic and self.light_state == 1:
                reward -= 25

        #FINISH CONDITION
        if self.d1_done and self.d2_done:
            reward += 20
            done = True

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

#explore vs exploit
def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.choice(actions)
    else:
        return actions[np.argmax(get_q_values(state))]

def standard_run(env):
    #constants for Q-learning
    alpha = 0.1
    gamma = 0.9
    episodes = 10000
    episode_rewards = [] #this is for the plot

    #training loop
    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0 

        while not done:
            #in the beggining the agent will make only random moves
            #and then it will make exploitation as the time passes by
            epsilon = max(0.05, 0.5 - ep/1000)
            action = choose_action(state,epsilon)
            next_state, reward, done = env.step(action)
            total_reward += reward   
            
            q_values = get_q_values(state)
            next_q = get_q_values(next_state)
            
            a_idx = actions.index(action)
            
            #Q(s,a)=Q(s,a)+α[r+γmax(Q(s',a'))-Q(s,a)]
            q_values[a_idx] += alpha * (
                reward + gamma * np.max(next_q) - q_values[a_idx]
            )
            
            state = next_state
        episode_rewards.append(total_reward)  

    print("\n=== TEST AFTER TRAINING ===\n")

    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        env.render()
        
        #make only the best actions (epsilon=0)
        action = choose_action(state, epsilon=0)  
        print("Action:", action)
        
        state, reward, done = env.step(action)
        total_reward += reward
        
        print("Reward:", reward)
        print("State:", state)
        print()

    print("Total reward:", total_reward)

    #this is for averaging the reward
    window = 100
    avg = np.convolve(
        episode_rewards,
        np.ones(window)/window,
        mode='valid'
    )

    plt.plot(avg)
    plt.xscale('log')  #logarithmic x axis
    plt.xlabel("Episodes (Log Scale)")
    plt.ylabel("Average Reward")
    plt.title("Training Progress")
    plt.show()


def main():

    env = GridWorld()

    while True:
        print("\nMenu:")
        print("1. Make Random Delivery World")
        print("2. Run fixed world")
        print("3. Exit")
        
        choice = input("Enter your choice: ")
        
        if choice == '1':
            env.randomize_world()
            q_table.clear()
            standard_run(env)
        elif choice == '2':
            print("You chose the standard world!")
            env.standard_world()
            q_table.clear()
            standard_run(env)
        elif choice == '3':
            print("Exiting the program!")
            break
        else:
            print("Invalid choice. Please select a valid option.")


if __name__ == "__main__":
    main()
