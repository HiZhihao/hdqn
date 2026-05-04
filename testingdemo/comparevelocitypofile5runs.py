from operator import truediv
from pickle import TRUE
import gym
#from utils import record_videos, show_videos
from statistics import mean
import numpy as np

import numpy as np
import pandas as pd
from collections import namedtuple
from matplotlib import pyplot as plt
from scipy.ndimage.filters import gaussian_filter1d
import seaborn as sns
#there might be two different way of plotting this 
# mean+min/max
# mean + variance

endpath5run='C:/Users/Bruce Zhang/Desktop/hdqnjournalwork/code for update(refined and tested )/testingenvironment40timesteps/end/profile.csv'
hierarchcial5run='C:/Users/Bruce Zhang/Desktop/hdqnjournalwork/code for update(refined and tested )/testingenvironment40timesteps/hdqn/profile.csv'


#  compare the 5 runs 
endstats_df = pd.read_csv(endpath5run)
hierarchcialstats_df = pd.read_csv(hierarchcial5run)

#plotsettings
mean_number=5
num_episodes=20
endreachendepisode=[]
hierarchcialreachendepisode=[]

for i_episode in range(num_episodes):
    if len(endreachendepisode)==mean_number:
        break
    if endstats_df[endstats_df['Episode'] == i_episode+1]['Reachend'].iloc[-1]==False:
        endreachendepisode.append(i_episode+1)

for i_episode in range(num_episodes):
    if len(hierarchcialreachendepisode)==mean_number:
        break
    if hierarchcialstats_df[hierarchcialstats_df['Episode'] == i_episode+1]['Reachend'].iloc[-1]==False:
       hierarchcialreachendepisode.append(i_episode+1)

# Filter data for these episodes
endfiltered_stats_df = endstats_df[endstats_df['Episode'].isin(endreachendepisode)]
# Calculating mean and variance of velocity for each time step
endaverage_velocities = endfiltered_stats_df.groupby('Time Step')['Velocity'].mean()
episodetimestep=len(endaverage_velocities)
xaxis=np.linspace(1,episodetimestep,episodetimestep)
endvariance_velocities = endfiltered_stats_df.groupby('Time Step')['Velocity'].std()
endlower_velocities=endaverage_velocities-endvariance_velocities
endhigher_velocities=endaverage_velocities+endvariance_velocities


# Filter data for these episodes
hierarchcialfiltered_stats_df = hierarchcialstats_df[hierarchcialstats_df['Episode'].isin(hierarchcialreachendepisode)]
# Calculating mean and variance of velocity for each time step
hierarchcialaverage_velocities = hierarchcialfiltered_stats_df.groupby('Time Step')['Velocity'].mean()
hierarchcialepisodetimestep=len(hierarchcialaverage_velocities)
hierarchcialvariance_velocities = hierarchcialfiltered_stats_df.groupby('Time Step')['Velocity'].std()
hierarchciallower_velocities=hierarchcialaverage_velocities-hierarchcialvariance_velocities
hierarchcialhigher_velocities=hierarchcialaverage_velocities+hierarchcialvariance_velocities

fig1=plt.figure(figsize=(10, 5))
plt.fill_between(xaxis,endlower_velocities,endhigher_velocities,alpha=0.5,linewidth=0)
plt.plot(xaxis,endaverage_velocities,label="Single-Level DRL controller")

plt.fill_between(xaxis,hierarchciallower_velocities,hierarchcialhigher_velocities,alpha=0.5,linewidth=0)
plt.plot(xaxis,hierarchcialaverage_velocities,label="Hierarchical DRL controller")


plt.xlabel('Time Step',fontsize=17)
plt.ylabel('Velocity (m/s)',fontsize=17)
plt.legend(fontsize=14)
fig1.savefig('5velocity.png')
# 
#  compare the 1 runs 
#plotsettings



num_episodes=20
endreachendepisode=[]
hierarchcialreachendepisode=[]

for i_episode in range(num_episodes):
    if  endreachendepisode:
        break
    if endstats_df[endstats_df['Episode'] == i_episode + 1]['Reachend'].iloc[-1]==False:
        endreachendepisode.append(i_episode+1)

for i_episode in range(num_episodes):
    if hierarchcialreachendepisode:
        break
    if hierarchcialstats_df[hierarchcialstats_df['Episode'] == i_episode + 1]['Reachend'].iloc[-1]==False:
       hierarchcialreachendepisode.append(i_episode+1)


# Filter data for these episodes
endfiltered_stats_df = endstats_df[endstats_df['Episode'].isin(endreachendepisode)]
# Calculating mean and variance of velocity for each time step
endaverage_velocities = endfiltered_stats_df.groupby('Time Step')['Velocity'].mean()
episodetimestep=len(endaverage_velocities)
xaxis=np.linspace(1,episodetimestep,episodetimestep)



# Filter data for these episodes
hierarchcialfiltered_stats_df = hierarchcialstats_df[hierarchcialstats_df['Episode'].isin(hierarchcialreachendepisode)]
# Calculating mean and variance of velocity for each time step
hierarchcialaverage_velocities = hierarchcialfiltered_stats_df.groupby('Time Step')['Velocity'].mean()
hierarchcialepisodetimestep=len(hierarchcialaverage_velocities)



fig2=plt.figure(figsize=(10, 5))
plt.plot(xaxis,endaverage_velocities,label="Single-Level DRL controller")
plt.plot(xaxis,hierarchcialaverage_velocities,label="Hierarchical DRL controller")
plt.xlabel('Time Step',fontsize=14)
plt.ylabel('Velocity (m/s)',fontsize=14)
plt.legend(fontsize=12)
fig2.savefig('1velocity.png')
