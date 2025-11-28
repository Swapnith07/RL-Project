# comparison.py

from __future__ import absolute_import
from __future__ import print_function
from sumolib import checkBinary

import sys
import random
import traci
import matplotlib.pyplot as plt
import numpy as np

from model import DQNAgent
from generator import SumoIntersection
from q_learning import QLearningAgent

# For reproducibility
np.random.seed(42)
random.seed(42)

if __name__ == '__main__':
    sumoInt = SumoIntersection()
    options = sumoInt.getOptions()

    if options.nogui:
        sumoBinary = checkBinary('sumo')
    else:
        sumoBinary = checkBinary('sumo-gui')

    episodes = 20  
    batch_size = 100

    # Initialize agents
    dqn_agent = DQNAgent()
    qlearn_agent = QLearningAgent(state_size=5, action_size=2) 

    try:
        dqn_agent.load('Models/reinf_traf_control.h5')
        print("DQN model loaded (evaluation mode)")
    except:
        print("No DQN model found — cannot evaluate. Exiting.")
        sys.exit(1)

    try:
        qlearn_agent.load('Models/qlearn_table.npy')
        print("Q-Learning table loaded")
    except:
        print("No Q-Learning table found, training from scratch")

    # Track performance
    dqn_waiting_times = []
    qlearn_waiting_times = []

    for e in range(episodes):
        print(f"\n--- EPISODE {e+1}/{episodes} ---")

        # === DQN AGENT (EVALUATION ONLY) ===
        haltTime_dqn = 0
        stepsCounter = 0

        try:
            traci.start([
                sumoBinary,
                "-c", "cross3ltl.sumocfg",
                "--start",
                "--no-step-log",
                "--no-warnings"
            ])
            traci.trafficlight.setPhase("0", 0)
            traci.trafficlight.setPhaseDuration("0", 200)

            while traci.simulation.getMinExpectedNumber() > 0 and stepsCounter < 7000:
                traci.simulationStep()
                state = sumoInt.getState()
                action = dqn_agent.act(state)
                signalLight = state[2]

                # Execute action (same logic as before)
                if(action == 0 and signalLight[0][0][0] == 0):
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 1); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 2); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 3); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward1 = traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si')
                    reward2 = traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 4); reward1 += traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si'); reward2 += traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si'); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 0 and signalLight[0][0][0] == 1):
                    reward1 = traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si')
                    reward2 = traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 4); reward1 += traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si'); reward2 += traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si'); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 1 and signalLight[0][0][0] == 0):
                    reward1 = traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si')
                    reward2 = traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 0); reward1 += traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si'); reward2 += traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si'); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 1 and signalLight[0][0][0] == 1):
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 5); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 6); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 7); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward1 = traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si')
                    reward2 = traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 0); reward1 += traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si'); reward2 += traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si'); haltTime_dqn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

            dqn_waiting_times.append(haltTime_dqn)
            print(f"Episode {e+1}: DQN Waiting Time = {haltTime_dqn}")

        except Exception as e:
            print(f"⚠️ DQN Simulation Failed: {e}")
            dqn_waiting_times.append(0)  # or skip
        finally:
            if 'traci' in locals():
                traci.close(wait=False)

        # === Q-LEARNING AGENT (TRAINING MODE) ===
        haltTime_qlearn = 0
        stepsCounter = 0

        try:
            traci.start([
                sumoBinary,
                "-c", "cross3ltl.sumocfg",
                "--start",
                "--no-step-log",
                "--no-warnings"
            ])
            traci.trafficlight.setPhase("0", 0)
            traci.trafficlight.setPhaseDuration("0", 200)

            while traci.simulation.getMinExpectedNumber() > 0 and stepsCounter < 7000:
                traci.simulationStep()
                state = sumoInt.getState()
                action = qlearn_agent.act(state)
                signalLight = state[2]

                # Same execution logic
                if(action == 0 and signalLight[0][0][0] == 0):
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 1); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 2); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 3); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward1 = traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si')
                    reward2 = traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 4); reward1 += traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si'); reward2 += traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si'); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 0 and signalLight[0][0][0] == 1):
                    reward1 = traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si')
                    reward2 = traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 4); reward1 += traci.edge.getLastStepVehicleNumber('1si') + traci.edge.getLastStepVehicleNumber('2si'); reward2 += traci.edge.getLastStepHaltingNumber('3si') + traci.edge.getLastStepHaltingNumber('4si'); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 1 and signalLight[0][0][0] == 0):
                    reward1 = traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si')
                    reward2 = traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 0); reward1 += traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si'); reward2 += traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si'); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                elif(action == 1 and signalLight[0][0][0] == 1):
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 5); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 6); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    for i in range(6): stepsCounter += 1; traci.trafficlight.setPhase('0', 7); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward1 = traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si')
                    reward2 = traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si')
                    for i in range(10): stepsCounter += 1; traci.trafficlight.setPhase('0', 0); reward1 += traci.edge.getLastStepVehicleNumber('4si') + traci.edge.getLastStepVehicleNumber('3si'); reward2 += traci.edge.getLastStepHaltingNumber('2si') + traci.edge.getLastStepHaltingNumber('1si'); haltTime_qlearn += sum(traci.edge.getLastStepHaltingNumber(edge) for edge in ['1si','2si','3si','4si']); traci.simulationStep()
                    reward = reward1 - reward2

                next_state = sumoInt.getState()
                qlearn_agent.learn(state, action, reward, next_state, False)

            qlearn_waiting_times.append(haltTime_qlearn)
            print(f"Episode {e+1}: Q-Learning Waiting Time = {haltTime_qlearn}")

        except Exception as e:
            print(f"Q-Learning Simulation Failed: {e}")
            qlearn_waiting_times.append(0)  # or skip
        finally:
            if 'traci' in locals():
                traci.close(wait=False)

        qlearn_agent.save('Models/qlearn_table.npy')

    # === PLOT RESULTS ===
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, episodes+1), dqn_waiting_times, marker='o', label='DQN (Pre-Trained)', color='blue')
    plt.plot(range(1, episodes+1), qlearn_waiting_times, marker='s', label='Q-Learning (Training)', color='orange')
    plt.axhline(y=338798, color='red', linestyle='--', label='Static Timing Baseline')
    plt.title('Traffic Waiting Time Comparison Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Total Waiting Time (Steps)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('waiting_time_comparison.png')
    plt.show()

    print("\n✅ Training Complete!")
    print(f"Final DQN Avg Waiting Time: {np.mean(dqn_waiting_times[-5:])}")
    print(f"Final Q-Learning Avg Waiting Time: {np.mean(qlearn_waiting_times[-5:])}")