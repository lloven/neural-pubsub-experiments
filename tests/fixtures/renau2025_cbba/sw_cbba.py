import pandas as pd
import numpy as np
from sw_utilities import *

class Agent:
    def __init__(self, agent_id: int, ressource, tasks,  weights = [1,1,1,1]):
        self.id = agent_id
        self.ressource = ressource.copy()
        self.tasks = tasks
        self.nb_tasks = len(tasks)
        self.weights = weights


        self.bundle = []

        self.bids = {t: -np.inf for t in range(self.nb_tasks)} # my agents bids
        self.winners = {t: -1 for t in range(self.nb_tasks)} # which agent is winning which task
        self.timestamps = {t: 0 for t in range(self.nb_tasks)} # when did I last update my knowledge of others

    def compute_bid(self, task_id: int) -> float: #maximisation assumed
        latency = 1 - normalise_qos(self.ressource["Latency"],"latency")
        bandwidth = 1 - normalise_qos(self.ressource["Bandwidth"],"bandwidth")
        cpu_ram_time = (self.tasks[task_id]["cpu"]+self.tasks[task_id]["ram"])*self.tasks[task_id]["Running_time"]
        p = self.ressource["Price"] * cpu_ram_time
        price = 1 - normalise_qos(p,"price", multiplier=cpu_ram_time)
        e = self.ressource["Energy"] * cpu_ram_time
        energy = 1 - normalise_qos(e,"energy", multiplier=cpu_ram_time)
        cost = self.weights[0] * bandwidth + self.weights[1] * latency + self.weights[2] * price + self.weights[3] *energy
        return cost



    def build_bundle(self):
        self.bundle = []
        l = 0
        while True:
            candidates = []
            for t in range(self.nb_tasks):
                task = self.tasks[t]
                t_cpu = task["cpu"]
                t_ram = task["ram"]
                t_storage = task["storage"]
                t_loc = task["Location"]
                requirement = (t_cpu,t_ram,t_storage,t_loc)
                #if the task is not in my bundle or if I am winning the task
                if t not in self.bundle and self.winners[t] in [-1, self.id]:
                    if is_available(requirement,self.ressource):
                        candidates.append(t)

            if len(candidates) == 0:
                break
            else:
                best_task, best_bid = None, -np.inf
                for t in candidates:
                    bid = self.compute_bid(t)
                    if bid > best_bid:
                        best_task, best_bid = t, bid

                if best_task is None:
                    break

            # Add the best task to bundle and update belief
            self.bundle.append(best_task)
            self.bids[best_task] = best_bid
            self.winners[best_task] = self.id
            self.timestamps[best_task] += 1
            # Decrease ressources available
            self.ressource["cpu"] = self.ressource["cpu"] - self.tasks[best_task]["cpu"]
            self.ressource["ram"] = self.ressource["ram"] - self.tasks[best_task]["ram"]
            self.ressource["storage"] = self.ressource["storage"] - self.tasks[best_task]["storage"]

    def communicate(self, other: 'Agent'):
        for t in range(self.nb_tasks):
            # Resolve timestamps
            if other.timestamps[t] > self.timestamps[t]:
                self._adopt_info(t, other)
            elif other.timestamps[t] == self.timestamps[t]:
                # Tie-breaking with bid
                if other.bids[t] > self.bids[t]:
                    self._adopt_info(t, other)
                elif other.bids[t] == self.bids[t]:
                    # Tie-breaking with discount
                    if other.ressource["Discount"] < self.ressource["Discount"]:
                        self._adopt_info(t, other)
                    elif other.ressource["Discount"] == self.ressource["Discount"]:
                        # Tie-breaking with agent ID
                        if other.winners[t] > self.winners[t]:
                            self._adopt_info(t, other)

    def _adopt_info(self, task_id: int, other: 'Agent'):
        self.bids[task_id] = other.bids[task_id]
        self.winners[task_id] = other.winners[task_id]
        self.timestamps[task_id] = other.timestamps[task_id]


    def prune_bundle(self):
        # Remove tasks after first lost one
        new_bundle = []
        for task in self.bundle:
            if self.winners[task] == self.id:
                new_bundle.append(task)
            else:
                # Increase ressources
                self.ressource["cpu"] = self.ressource["cpu"] + self.tasks[task]["cpu"]
                self.ressource["ram"] = self.ressource["ram"] + self.tasks[task]["ram"]
                self.ressource["storage"] = self.ressource["storage"] + self.tasks[task]["storage"]
        self.bundle = new_bundle



def cbba(agents):
    converged = False
    while not converged:
        for agent in agents:
            agent.build_bundle()

        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                agents[i].communicate(agents[j])
                agents[j].communicate(agents[i])

        old_bundles = [a.bundle.copy() for a in agents]

        for agent in agents:
            agent.prune_bundle()

        new_bundles = [a.bundle for a in agents]
        converged = old_bundles == new_bundles

    return agents[0].winners

