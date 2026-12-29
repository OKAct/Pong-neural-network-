import torch 
import numpy as np
from torch._C import dtype


class ReplayBuffer():
    def __init__(self,max_size,input_shape,device="cpu"):
           self.mem_size= max_size 
           self.mem_ctr = 0
           self.state_memory=np.zeros((self.mem_size,*input_shape),dtype=np.uint8)
           self.next_state_memeory=np.zeros((self.mem_size,*input_shape),dtype=np.uint8) 
           self.action_memory = np.zeros(self.mem_size,dtype=np.uint8)
           self.reward_memory= np.zeros(self.mem_size,dtype=np.uint8)
           self.terminal_memory= np.zeros(self.mem_size,dtype=np.uint8)

           self.device = device



    def check_play(self,batch_size):
        if self.mem_ctr>(batch_size*5):
            return True
        else:
            return False


    def store_transition(self,state,action,reward,next_state,done):

        index = self.mem_ctr % self.mem_size

        self.state_memory[index] = state
        self.next_state_memeory[index] = next_state
        self.action_memory[index] = torch.tensor(action).detach().cpu()
        self.reward_memory[index] = reward
        self.terminal_memory = done

        
        self.mem_ctr+=1




    def sample_buffer(self,batch_size):
        max_mem= min(self.mem_ctr,self.mem_size)
        batch  = np.random.choice(max_mem,batch_size)

        states = self.state_memory[batch]
        next_state = self.next_state_memeory[batch]
        actions = self.action_memory[batch]
        reward = self.reward_memory[batch]
        dones = self.terminal_memory[batch]


        states = torch.tensor(states,dtype=torch.float32).to(self.device)
        next_state= torch.tensor(next_state,dtype=torch.float32).to(self.device)
        actions= torch.tensor(actions,dtype=torch.float32).to(self.device)
        reward= torch.tensor(reward,dtype=torch.float32).to(self.device)
        dones= torch.tensor(dones,dtype=torch.bool).to(self.device)


        return states,next_state,actions,reward,dones





