#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 03:47:20 2025

@author: victorpoulin-therrien
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 02:18:46 2025

@author: victorpoulin-therrien
"""

import graphviz

# Create a directed graph
dot = graphviz.Digraph(comment='LATE DAG')

# Set graph attributes for better visualization
dot.attr(rankdir='LR')  # Left to right layout, change to 'TB' for top to bottom
dot.attr('node', shape='circle', style='filled', fillcolor='#00B0F0', 
         fontcolor='white', fontsize='12', width='0.8')
dot.attr('edge', color='dimgray')

# Add nodes with subscripts
nodes = {
    'X': 'X',
    'C': 'C',
    'Y': 'Y',
    'S': 'S',
    'Z': 'Zᵣ',
    'D': 'D',
    'U': 'U'
}

for node_id, label in nodes.items():
    dot.node(node_id, label)

# Add edges
edges = [
    ('Z', 'D'), ('D', 'Y'),
    ('U', 'D'), ('U', 'Y'),
    ('C', 'X'), ('C', 'Y'), ('C', 'S'),
    ('X', 'Y'), ('X', 'S'),
]



for source, target in edges:

        dot.edge(source, target)

# --- Legend (bottom-right, no visible edges) ---
legend_label = (
    "Zᵣ: Instrument (stratified by mode): Subsidy level (Free vs 10%)\n"
    "D: Treatment received (voucher uptake)\n"
    "U: Compliance type (complier vs never-taker)\n"
    "X: Pre-treatment covariates\n"
    "Y: Birth since baseline\n"
    "S: Selection/Measurement\n"
    "C: Context/Province FE"
)

# Put the legend on the bottom rank
with dot.subgraph() as s:
    s.attr(rank='sink')
    s.node(
        'LEGEND',
        legend_label,
        shape='box',
        style='rounded',
        fontname='Helvetica',
        fontsize='11',
        margin='0.12,0.08',
        width='3.2',   # controls min box width
        height='0.1',  # keeps it compact vertically
        fontcolor='#dimgray',
        color='#00B0F0',
        fillcolor='white'
    )

# Nudge it to the bottom-right by tethering it (invisibly) to rightmost nodes
dot.edge('D', 'LEGEND', style='invis', constraint='true', minlen='3')
dot.edge('Y', 'LEGEND', style='invis', constraint='true', minlen='2')

dot.attr(label="Figure 3. Estimating LATEᵣ using Free vs 10% as Z")
dot.attr(labelloc='t')   # 't' = top, 'b' = bottom
dot.attr(labeljust='c')  # 'c' = centered
dot.attr(fontname='Helvetica', fontsize='14', fontcolor='black')

# Render the graph
dot.render('LATE_dag', format='pdf', cleanup=True)  # Creates PDF
