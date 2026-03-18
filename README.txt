If you download the whole project, please open the html file! You can see overthing there.

If you want to run the python program:

There are two python files in this project
delivery_two_packets.py and delivery_one_packet.py
The delivery_two_packets.py has a menu choice

How to  run(in terminal):
python "path/to/script.py"
or if you open the folder into vscode:
python "delivery_two_packets.py"
and 
python "delivery_one_packet.py"

Choice 1. Make random world 
if you want to make another action later delete the plot.
Choice 2. Run premade world
If you want to change the behaviour change the reward in
the wait action and the red light state
Here:
        if action == "WAIT":
            if self.agent_pos == self.traffic and self.light_state == 1:
                reward = +2   #CHANGE THIS
            else:
                reward = -3    #there is no need to wait
