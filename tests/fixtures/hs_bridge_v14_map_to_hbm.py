"""hs_bridge v14-multicore (312dc37) compile_network.map_to_hbm_fpga, copied
verbatim below the header so tests/test_sim_match.py can check the
row-packing swap without hs_bridge installed. N_NG and DATA_PER_ROW are the
values hs_bridge's config gives for the v14 hardware."""
import logging
from math import ceil

import numpy as np
from tqdm import tqdm

N_NG = 16
DATA_PER_ROW = 8
sixteen_flag = True


def map_to_hbm_fpga(connectome, n_cores, to_fpga=True):
    """Creates HBM Data Structure

    Creates a representation of the axon pointers, neuron pointers, and synapse weights in HBM memory

    Parameters
    ----------
    axons : dict
        Dictionary specifying axons in the network. Key: Axon Number Value: Synapse Weights
    network : dict
        Dictionary specifying neurons in the network. Key: Neuron Number Value: Synapse Weights
    assignment : dict
        Dictionary specifying neurons mapped to each core. Key: core number Value: tuple of (neuron number, core number)
    n_cores : int
        The number of cores peresent in the CRI system
    to_fpga : bool, optional
        This parameter is depracated and has no effect. (the default is True)

    Returns
    -------
    hbm : dict
        Dictionary specifying the structure of data in memory for each core. Key: core number Value: tuple of (pointer,data) where pointer is a numpy array of tuples representing offsets into hbm memory and data is a list of lists tuples representing synapses.
    """

    # Should operate indpendent of the number of clusters
    # Return a dict of hbm ptrs and data for each cluster

    hbm = {}

    rows_per_ptr = ceil(N_NG / DATA_PER_ROW) #the number of rows needed to represent one 'slot' in hbm for all neuron groups

    #Map only the cores that actually hold neurons.  Iterating range(n_cores)
    #would build empty structures for unused cores and, before the filters
    #below existed, gave every core a copy of the whole network.
    cores_used = connectome.get_cores_used()
    if len(cores_used) > n_cores:
        raise ValueError("partition uses %d cores but the topology has %d"
                         % (len(cores_used), n_cores))

    for core_idx in cores_used:

        current = 0 #the current index into HBM measured in number of rows
        axon_ptrs = []
        axon_data = []

        ############################
        # Handle the Axons
        ############################
        #only this core's axons -- their order here defines the per-core axon
        #index that update_core_axon_idx assigned
        axons = connectome.get_core_axons(core_idx)
        #breakpoint()
        for axonKey in tqdm(axons): #iterate through all axons
            axon = axons[axonKey]
            weights = axon.get_synapses() # synapses of the axon
            used_weights = np.ones(len(weights)) #track if a weight has been tiled into hbm, for some reason 0 represents having been placed
            num_rows = 0
            row_offset = 0 
             
            if not weights: #the axon has no synapses
                logging.warning("Axon with no synapses detected") #It would be very unusual to intentionally instantiate an axon with no synapses
                if sixteen_flag:
                    # if there is no weights we append NG_Num number of rows of empty synapses and a pointer to those rows
                    for i in range(rows_per_ptr):#append the minimum number of rows
                        axon_data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
                    axon_ptrs.append((current, current + (rows_per_ptr - 1)))
                    current += rows_per_ptr
                    row_offset += 1
                else:
                    axon_data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
                    axon_ptrs.append((current, current))
                    current += 1
                    row_offset += 1
                continue
            #axon has synapses
            while sum(used_weights) != 0: #itterate until all weights are placed
                row = np.zeros(N_NG).astype(object) #generate blank row
                for w in range(len(weights)): #itterate trough row
                    if used_weights[w] != 0: #if there are weights left
                        column = weights[w].get_postsynapticNeuron().get_coreTypeIdx() % N_NG #calculate column weight needs to fit into
                        if row[column] == 0: #if column is empty slot in weight
                            #breakpoint()
                            row[column] = (
                                0,
                                np.floor(weights[w].get_postsynapticNeuron().get_coreTypeIdx() / N_NG),
                                weights[w].get_weight(),
                            )
                            weights[w].set_index(row_offset, column)
                            if getattr(weights[w], 'rule', 0):   # plasticity: (op, dest, weight, delay=default, src=layout, rule)
                                row[column] = tuple(row[column]) + (None, None, int(weights[w].rule))

                            used_weights[w] = 0


                row = [r if r != 0 else (0, 0, 0) for r in row] #create row with empyt data for unused columns
                if sixteen_flag: #stack data to fit into the shape of HBM, i.e. a row of 16 neuron groups is really
                    #two rows of 8 HBM enteries
                    num_rows += rows_per_ptr
                    temp = np.empty(len(row), dtype=object)
                    temp[:] = row
                    axon_row_list = temp.reshape(-1, DATA_PER_ROW)
                    axon_row_list = np.flip(axon_row_list, axis=0)
                    for axon_row in axon_row_list:
                        axon_data.append(axon_row.tolist())
                    row_offset += 1


            if sixteen_flag:#enter the pointers
                axon_ptrs.append((current, current + num_rows - 1))
                current += num_rows


        if sixteen_flag:
            if len(axon_ptrs) % N_NG != 0:
                # make sure the row is filled with axon pointers TODO: do we just care the row is full or should the number
                # of axon pointers be divisable by 16
                # The correct answer is the total number of axon pointers should be evenly divisable by N_NG
                for j in range(N_NG - len(axon_ptrs) % N_NG):
                    axon_ptrs.append((current, current + rows_per_ptr - 1))
                    current += rows_per_ptr
                    row_offset += 1
                    for i in range(rows_per_ptr):
                        axon_data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
        dt = np.dtype("object,object")
        if sixteen_flag:
            #reshape the axon ptrs to fit the shape of HBM like for the weights above
            axon_ptrs = np.array(axon_ptrs, dtype=dt).reshape((-1, DATA_PER_ROW))
        #################################
        # Handle the Neurons
        #################################
        ptrs = []
        data = []
        #only this core's neurons, ordered by model, indices restarting at 0
        neurons = connectome.get_class_ordered_list(core=core_idx)
        #indicies need to get reassigned to match the structure in HBM

        #cutoffs = pad_neurons(neurons)
        #breakpoint()
        for neuronKey,neuron in tqdm(neurons):
            #neuron = neurons[neuronKey]
            weights = neuron.get_synapses()
            used_weights = np.ones(len(weights))
            num_rows = 0
            row_offset = 0 

            if not weights: #neuron has no synapses
                if sixteen_flag:
                    # if no weights create a pointer to NG_num rows of zero synapses
                    for i in range(rows_per_ptr):
                        data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
                    # data.append([(0,0,0) for r in range(DATA_PER_ROW)])
                    ptrs.append((current, current + (rows_per_ptr - 1)))
                    current += rows_per_ptr
                    row_offset += 1
                continue

            space_for_spike = False #each neuron needs a little slot in it's weights section in hbm for writitng spikes
            while sum(used_weights) != 0:#if all weights haven't been placed
                # Create a row
                row = np.zeros(N_NG).astype(object)

                for w in range(len(weights)):
                    if used_weights[w] != 0:
                        column = weights[w].get_postsynapticNeuron().get_coreTypeIdx() % N_NG
                        if row[column] == 0:
                            row[column] = (
                                0,
                                np.floor(weights[w].get_postsynapticNeuron().get_coreTypeIdx() / N_NG),
                                weights[w].get_weight(),
                            )
                            weights[w].set_index(row_offset, column)
                            if getattr(weights[w], 'rule', 0):   # plasticity: (op, dest, weight, delay=default, src=layout, rule)
                                row[column] = tuple(row[column]) + (None, None, int(weights[w].rule))
                            used_weights[w] = 0

                row = [r if r != 0 else (0, 0, 0) for r in row]
                if sixteen_flag:
                    num_rows += rows_per_ptr
                    row_offset += 1
                if (0, 0, 0) in row:
                    space_for_spike = True

                if not row:
                    logging.info("empty neuron row found")
                if sixteen_flag:
                    # num_rows += rows_per_ptr
                    temp = np.empty(
                        len(row), dtype=object
                    )  # numpy get's weird about reshaping object arrays
                    temp[:] = row
                    # print(temp)
                    neuron_row_list = temp.reshape(-1, DATA_PER_ROW)
                    neuron_row_list = np.flip(neuron_row_list, axis=0)
                    # print(axon_row_list)
                    # print(DATA_PER_ROW)
                    for neuron_row in neuron_row_list:
                        # print(axon_row.tolist())
                        data.append(neuron_row.tolist())
                else:
                    data.append(row)

            # No place for spike data, we add an additional empty row
            # TODO: is it sufficient to simply add one extra row or does in
            # need to be rows_per_ptr number of empty rows?
            # I'm pretty sure it needs to be rows_per_ptr number of empty rows
            if not space_for_spike:
                if sixteen_flag:
                    for i in range(rows_per_ptr):
                        data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
                    # data.append([(0,0,0) for r in range(DATA_PER_ROW)])
                    num_rows += rows_per_ptr
                    row_offset += 1
            ptrs.append((current, current + num_rows - 1))
            current += num_rows

        if len(ptrs) % N_NG != 0:
            #print("need to pad neuron pointers")
            #print(ptrs)
            if sixteen_flag:
                for j in range(N_NG - len(ptrs) % N_NG):
                    ptrs.append((current, current + (rows_per_ptr - 1)))
                    current += rows_per_ptr
                    row_offset += 1
                    for i in range(rows_per_ptr):
                        data.append([(0, 0, 0) for r in range(DATA_PER_ROW)])
        dt = np.dtype("object,object")
        if sixteen_flag:
            ptrs = np.array(ptrs, dtype=dt).reshape((-1, DATA_PER_ROW))
        data = axon_data + data



        hbm[core_idx] = (axon_ptrs, ptrs, data)
        
        ptrs = np.vstack((axon_ptrs, ptrs))
        

       

    return hbm # TODO this will need to be fixed for when we move to multicore, it currently only returns hbm for a single core


