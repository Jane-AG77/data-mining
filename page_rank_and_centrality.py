"""
Network Analysis and PageRank
Academic project completed during CSCI307: Data Mining at College of the Holy Cross, 2025

Key concepts: network centrality, stoachastic adjacency matrices, teleportation, PageRank.

The PageRank function was provided by Professor Mohsin.
wiki-Vote.txt is from Stanford SNAP: https://snap.stanford.edu/data/wiki-Vote.html?
"""

import networkx as nx
import numpy as np

#graph utilized
lm = nx.les_miserables_graph()

#go through all edges and if second val is node, increment by 1 (for directed graph)
def findDegree(node, edges):
    degree = 0
    for i in range (0, len(edges)):
        if(edges[i][1] == node):
            degree = degree + 1
    return degree

#go through all nodes and find shortest path to them from argument node, keep largest
def findMaxPath(graph, nodes, node):
    curLongest = 0
    for i in range(0, len(nodes)):
        curPath = nx.shortest_path_length(graph, node, nodes[i])
        if curPath > curLongest:
            curLongest = curPath
    return curLongest

#returns betweenness centrality
def betweenness(nodes, graph):
    betVals = [0 for _ in range(len(nodes))]
    for i in range (0, len(nodes) - 1): #for each pair of nodes 
        for j in range (i+1, len(nodes)):
            #begin with cutoff = 2
            cutoff = 2 #work with increasing cutoff because nx.all_simple_paths has very long runtime if no cutoff used 
            foundPath = False
            while(not(foundPath)): #while a path isn't found with given cutoff, keep trying increasing cutoffs
                simplePaths = nx.all_simple_paths(graph, nodes[i], nodes[j], cutoff = cutoff)
                simplePaths = list(simplePaths)
                if (len(simplePaths) > 0):
                    foundPath = True
                else:
                    cutoff = cutoff + 1
            for k in range (0, len(nodes)): #for all nodes, go through simple paths and see how many times the node is in a path
                numContains = 0
                for l in range (0, len(simplePaths)):
                    if(nodes[k] in simplePaths[l]):
                        numContains = numContains + 1
                numContains = numContains / len(simplePaths)
                betVals[k] = betVals[k] + numContains
    return betVals

#creates and returns stochastic adjacency matrix
def stoc_adj_mat(G):
    #set up variables, including empty matrix
    edges = list(G.edges)
    nodes = list(G.nodes)
    length = len(nodes)
    matrix = np.zeros((length, length))
    numOut = np.zeros(length)
    for i in range (0, len(edges)): #for all edges, find indices and update stochastic adjacency matrix
        startNode = edges[i][0]
        startIndex = -1
        endNode = edges[i][1]
        endIndex = -1
        for j in range(0, len(nodes)):
            if(startNode == nodes[j]):
                startIndex = j
                numOut[j] = numOut[j] + 1 #update out degree
                break
        for j in range(0, len(nodes)):
            if(endNode == nodes[j]):
                endIndex = j
                break
        matrix[endIndex][startIndex] = 1 #for now, make any edges 1s
    for i in range(0, len(nodes)): #for all nodes, update to fractions
        if(numOut[i] == 0): #if out degree is 0, update everything to 1/numNodes
            for j in range(0, len(nodes)):
                matrix[j][i] = 1/length
        else: #otherwise, update to current val / outdegree
            numTotal = numOut[i]
            for j in range(0, len(nodes)):
                matrix[j][i] =  matrix[j][i] / numTotal
    return matrix

#code for this function is from Prof. Mohsin, CSCI307
def PageRank(M):
    """
    input:  M is the stochastic adjacency matrix.
            represented as a n x n numpy array, where n is the number of nodes.
            each column should add up to 1
    
    returns:
            r, the rank vector
            represented as a n length numpy array
    """ 
    n = len(M)
    
    # initializes our guess as [1/n, 1/n, ..., 1/n]
    r = np.ones(n) / n

    # iteratively updates our guess till the rank vector doesn't change significantly anymore
    for t in range(50):
        oldr = r
        r = np.matmul(M, r)
        if(np.linalg.norm(r - oldr) < 0.0001):
            break
            
    return r

#calculates stochastic adjacency matrix using teleportation 
def teleport(stochMat):
    #applies formula given using B = .85
    length = len(stochMat)
    B = 0.85
    newMat = np.empty((length, length))
    for i in range(0, length):
        for j in range(0, length):
            newMat[i][j] = B * stochMat[i][j] + ((1 - B) * (1/length))
    return newMat

#store number of nodes, list of nodes, and beginning min/max vals
numNodes = len(lm.nodes)
nodes = list(lm.nodes)
minPath = 100
maxPath = -2
#loop through each node pairing and find min/max path
for i in range (0, numNodes - 1):
    for j in range (i + 1, numNodes):
        curPath = nx.shortest_path_length(lm, nodes[i], nodes[j])
        if curPath > maxPath:
            maxPath = curPath
        if curPath < minPath:
            minPath = curPath
print("Radius and Diameter:")
print(minPath)
print(maxPath)

#store edges and beginning importance
edges = list(lm.edges)
maxDegree = -1
importantNode = nodes[0]
#go through all nodes and find highest in degree
for i in range(0, numNodes):
    curDegree = findDegree(nodes[i], edges)
    if curDegree > maxDegree:
        maxDegree = curDegree
        importantNode = nodes[i]
print("Important node by degree centrality:")
print(importantNode)

#go through all nodes and find largest eccentricity centrality
minEcCen = 1/100
importantNode = nodes[0]
for i in range(0, numNodes):
    curMinEcCen = 1/findMaxPath(lm, nodes, nodes[i])
    if(curMinEcCen > minEcCen):
        minEcCen = curMinEcCen
        importantNode = nodes[i]
print("Important node by eccentricity centrality:")
print(importantNode)

#go through all nodes and find largest betweenness
vals = betweenness(nodes, lm)
curBet = 0
curNode = nodes[i]
for i in range (0, numNodes):
    if(vals[i] > curBet):
        curBet = vals[i]
        curNode = nodes[i]
print("Important node by betweenness centrality:")
print(curNode)

#create DiGraph
myGraph = nx.DiGraph()
myGraph.add_edge("0", "1")
myGraph.add_edge("1", "2")
myGraph.add_edge("1", "3")
myGraph.add_edge("2", "0")
myGraph.add_edge("3", "0")
myGraph.add_edge("3", "4")
myGraph.add_edge("4", "5")
myGraph.add_edge("5", "6")
myGraph.add_edge("6", "4")
stocMat = stoc_adj_mat(myGraph)

print("Stochastic Adjacency Matrix:")
print(stocMat)
print(PageRank(stocMat))

print("Stochastic Adjacency Matrix Using Teleportation:")
teleportStocMat = teleport(stocMat)
print(PageRank(teleportStocMat))

print("Comparison Using nx.pagerank:")
print(nx.pagerank(myGraph))

#go through wiki-Vote.txt and create new graph
wikiGraph = nx.DiGraph()
with open("wiki-Vote.txt") as f:
    txt = f.read()
    lines = txt.splitlines()
    lines = lines[4:]
    for line in lines:
        words = line.split()
        wikiGraph.add_edge((words[0]), (words[1]))
wikiedges = (list(wikiGraph.edges))
wikinodes = (list(wikiGraph.nodes))

#create stochastic adjacency matrix with teleportation
stocWikiVote = stoc_adj_mat(wikiGraph)
updatedVote = teleport(stocWikiVote)

#do pagerank and find top 10 values
rankedWiki = PageRank(updatedVote)
topTen = np.zeros(10)
topTenIndex = [None] * 10

for i in range(0, len(rankedWiki)):
    newVal = rankedWiki[i]
    newIndex = wikinodes[i]
    for j in range(0, 10):
        if(newVal) > topTen[j]:
            temp = topTen[j]
            topTen[j] = newVal
            newVal = temp
            temp = topTenIndex[j]
            topTenIndex[j] = newIndex
            newIndex = temp
print("Top 10 nodes by rank importance:")      
print(topTenIndex)
