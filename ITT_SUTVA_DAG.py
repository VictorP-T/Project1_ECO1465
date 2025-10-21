import graphviz

# Create a directed graph
dot = graphviz.Digraph(comment='ITT SUTVA')

# Set graph attributes for better visualization
dot.attr(rankdir='LR')  # Left to right layout, change to 'TB' for top to bottom
dot.attr('node', shape='circle', style='filled', fillcolor='#00B0F0', 
         fontcolor='white', fontsize='12', width='0.8')
dot.attr('edge', color='dimgray')

# Add nodes with subscripts
nodes = {
    'T': 'T',
    'X': 'X',
    'C': 'C',
    'Y': 'Y',
    'S': 'S',
    'M': 'M'
}

for node_id, label in nodes.items():
    dot.node(node_id, label)

# Add edges
edges = [
    ('T', 'M'),
    ('C', 'X'), ('C', 'S'), ('C', 'M'),
    ('X', 'S'), ('X', 'M'), ('M', 'Y'),
    ('Y', 'S'), ('C', 'T')
]



for source, target in edges:

        dot.edge(source, target)

# --- Legend (bottom-right, no visible edges) ---
legend_label = (
    "T: Treatment\n"
    "X: Pre-treatment covariates\n"
    "Y: Birth since baseline\n"
    "S: Selection/Measurement\n"
    "C: Context/Province FE\n"
    "M: Mediators (contraception use/coupon uptake/pregnancy)\n"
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


dot.edge('Y', 'LEGEND', style='invis', constraint='true', minlen='2')



dot.attr(label="Figure 1. ITT and SUTVA DAG")
dot.attr(labelloc='t')   # 't' = top, 'b' = bottom
dot.attr(labeljust='c')  # 'c' = centered
dot.attr(fontname='Helvetica', fontsize='14', fontcolor='black')

# Render the graph
dot.render('ITT_SUTVA', format='pdf', cleanup=True)  # Creates PDF
