import graphviz

# Helper function for consistent node styling
def style_node(dot, name, label, shape='box', color='black', fill='white', style='filled'):
    dot.node(name, label, shape=shape, style=style, fillcolor=fill, color=color, fontname='Helvetica')

# =================================================================
# 1. Baseline: Standard Sparse MoE (Top-k)
# =================================================================
def create_sparse_moe():
    dot = graphviz.Digraph(comment='Sparse MoE', format='png')
    dot.attr(rankdir='TB', compound='true', ranksep='0.6', nodesep='0.5')
    dot.attr(label=r'\nFigure 1: Baseline Sparse Mixture-of-Experts (Top-k)\nA single gate selects a subset of experts per example.', labelloc='b', fontname='Helvetica', fontsize='12')

    # Input
    style_node(dot, 'Input', 'Input Batch\n(Small Data)', shape='oval', fill='#E1F5FE', color='#0288D1')
    
    # Gating
    style_node(dot, 'Gate', 'Gating Network\n(Softmax / Top-k)', shape='diamond', fill='#FFF9C4', color='#FBC02D')
    
    # Experts Cluster
    with dot.subgraph(name='cluster_experts') as c:
        c.attr(label='Layer of Experts', style='dashed', color='#9E9E9E', fontname='Helvetica')
        style_node(c, 'E1', 'Expert 1\n(e.g., MLP)', fill='#F1F8E9', color='#689F38')
        style_node(c, 'E2', 'Expert 2\n(e.g., CNN)', fill='#F1F8E9', color='#689F38')
        style_node(c, 'E3', 'Expert 3\n(e.g., Identity)', fill='#F1F8E9', color='#689F38')

    # Aggregation & Output
    style_node(dot, 'Agg', 'Sparse Weighted Sum\nΣ G(x)ᵢ · E(x)ᵢ', shape='box', fill='#E0F2F1', color='#009688')
    style_node(dot, 'Output', 'Prediction', shape='oval', fill='#E1F5FE', color='#0288D1')

    # Edges - Main data flow
    dot.edge('Input', 'Gate', penwidth='1.2')
    dot.edge('Input', 'E1')
    dot.edge('Input', 'E2')
    dot.edge('Input', 'E3')

    # Edges - Gating weights (Sparse selection)
    dot.edge('Gate', 'E1', style='dashed', label='Top-k weight', fontcolor='#FBC02D')
    dot.edge('Gate', 'E2', style='dashed')
    dot.edge('Gate', 'E3', style='dotted', label='zeroed', fontcolor='#9E9E9E')

    # Edges - to Aggregation
    dot.edge('E1', 'Agg')
    dot.edge('E2', 'Agg')
    dot.edge('E3', 'Agg', style='dotted')
    dot.edge('Agg', 'Output', penwidth='1.2')

    dot.render('fig1_sparse_moe', cleanup=True)
    print("Generated: fig1_sparse_moe.png")


# =================================================================
# 2. Hierarchical MoE (HMoE)
# =================================================================
def create_hierarchical_moe():
    dot = graphviz.Digraph(comment='Hierarchical MoE', format='png')
    dot.attr(rankdir='TB', compound='true', ranksep='0.7')
    dot.attr(label=r'\nFigure 2: Hierarchical Mixture-of-Experts (HMoE)\nRouting decisions are made at multiple levels (coarse-to-fine).', labelloc='b', fontname='Helvetica', fontsize='12')

    style_node(dot, 'Input', 'Input Data', shape='oval', fill='#E1F5FE', color='#0288D1')
    
    # Level 1 (Root)
    style_node(dot, 'L1_Gate', 'Level 1 Gate\n(Root Router)', shape='diamond', fill='#FFE0B2', color='#F57C00')

    # Level 2 - Branch A
    with dot.subgraph(name='cluster_L2A') as c:
        c.attr(label='Branch A (e.g., High Freq.)', style='rounded,dashed', color='#5C6BC0')
        style_node(c, 'L2A_Gate', 'Level 2 Gate A', shape='diamond', fill='#FFF9C4', color='#FBC02D')
        style_node(c, 'E1', 'Expert A1', fill='#F1F8E9')
        style_node(c, 'E2', 'Expert A2', fill='#F1F8E9')
        c.edge('L2A_Gate', 'E1', style='dashed')
        c.edge('L2A_Gate', 'E2', style='dashed')

    # Level 2 - Branch B
    with dot.subgraph(name='cluster_L2B') as c:
        c.attr(label='Branch B (e.g., Low Freq.)', style='rounded,dashed', color='#EC407A')
        style_node(c, 'L2B_Gate', 'Level 2 Gate B', shape='diamond', fill='#FFF9C4', color='#FBC02D')
        style_node(c, 'E3', 'Expert B1', fill='#F1F8E9')
        style_node(c, 'E4', 'Expert B2', fill='#F1F8E9')
        c.edge('L2B_Gate', 'E3', style='dashed')
        c.edge('L2B_Gate', 'E4', style='dashed')

    # Aggregation per branch (logical)
    style_node(dot, 'Agg_A', 'Sum A', shape='point')
    style_node(dot, 'Agg_B', 'Sum B', shape='point')
    
    dot.edge('E1', 'Agg_A'); dot.edge('E2', 'Agg_A')
    dot.edge('E3', 'Agg_B'); dot.edge('E4', 'Agg_B')

    # Final Aggregation
    style_node(dot, 'Final_Agg', 'Final Weighted Sum', shape='box', fill='#E0F2F1', color='#009688')
    style_node(dot, 'Output', 'Prediction', shape='oval', fill='#E1F5FE', color='#0288D1')

    # Main Flow Edges
    dot.edge('Input', 'L1_Gate', penwidth='1.2')
    dot.edge('L1_Gate', 'L2A_Gate', label='P(A|x)', fontcolor='#F57C00')
    dot.edge('L1_Gate', 'L2B_Gate', label='P(B|x)', fontcolor='#F57C00')
    
    # Input to experts (omitted for clarity in some diagrams, but present in math)
    dot.edge('Input', 'E1', style='invis'); dot.edge('Input', 'E3', style='invis')

    dot.edge('Agg_A', 'Final_Agg', label='weighted by P(A|x)')
    dot.edge('Agg_B', 'Final_Agg', label='weighted by P(B|x)')
    dot.edge('Final_Agg', 'Output', penwidth='1.2')

    dot.render('fig2_hierarchical_moe', cleanup=True)
    print("Generated: fig2_hierarchical_moe.png")


# =================================================================
# 3. Meta-MoE (Full Joint Adaptation - Thesis Core)
# =================================================================
def create_meta_moe_full():
    dot = graphviz.Digraph(comment='Meta-MoE Full', format='png')
    dot.attr(rankdir='TB', compound='true', ranksep='0.8', nodesep='0.6')
    label_text = r'\nFigure 3: Meta-Learning applied to MoE (Joint Adaptation)\nBoth the Gate (Φ) and Experts (Θ) are adapted in the inner loop onto a task-specific support set.'
    dot.attr(label=label_text, labelloc='b', fontname='Helvetica', fontsize='12')

    # --- OUTER LOOP (Initialization) ---
    with dot.subgraph(name='cluster_outer') as c:
        c.attr(label='Outer Loop: Meta-Initialization (Learned across tasks)', color='#7B1FA2', style='dashed', penwidth='1.5')
        style_node(c, 'Init_Gate', 'Gate Init\nΦ', shape='doublecircle', fill='#E1BEE7', color='#7B1FA2')
        style_node(c, 'Init_Experts', 'Experts Init\nΘ', shape='doublecircle', fill='#E1BEE7', color='#7B1FA2')

    # --- INNER LOOP (Adaptation Step) ---
    with dot.subgraph(name='cluster_inner') as c:
        c.attr(label='Inner Loop: Task Adaptation (Support Set)', color='#0288D1', style='rounded', bgcolor='#F5F5F5')
        
        style_node(c, 'Support_Data', 'Support Set\n(x_s, y_s)', shape='cylinder', fill='#BBDEFB', color='#0288D1')
        
        # Gradient Descent Operation
        style_node(c, 'GD_Step', 'Gradient Descent\nθ\' = θ - α∇L(θ)', shape='rect', fill='#FFCCBC', color='#D84315')
        
        # Adapted Parameters (Fast Weights)
        style_node(c, 'Adapt_Gate', 'Adapted Gate\nΦ\'', shape='diamond', fill='#C8E6C9', color='#2E7D32')
        style_node(c, 'Adapt_Experts', 'Adapted Experts\nΘ\'', shape='hexagon', fill='#C8E6C9', color='#2E7D32')

        # Edges within inner loop
        c.edge('Support_Data', 'GD_Step')
        c.edge('GD_Step', 'Adapt_Gate')
        c.edge('GD_Step', 'Adapt_Experts')

    # --- INFERENCE (Query Set) ---
    with dot.subgraph(name='cluster_inference') as c:
        c.attr(label='Inference: Evaluation (Query Set)', color='#009688', style='invis')
        style_node(c, 'Query_Data', 'Query Set\n(x_q)', shape='oval', fill='#E0F2F1', color='#009688')
        
        # Logical nodes for routing
        style_node(c, 'Router', 'Routing\nWeights', shape='point')
        style_node(c, 'Agg', 'Weighted\nSum', shape='box', fill='#FFF9C4')
        style_node(c, 'Prediction', 'Prediction\nŷ_q', shape='oval', fill='#E1F5FE', color='#0288D1')

    # --- FLOW EDGES ---
    # Init to GD
    dot.edge('Init_Gate', 'GD_Step', style='dashed', label='initial params', fontcolor='#7B1FA2')
    dot.edge('Init_Experts', 'GD_Step', style='dashed')

    # Inference Flow using ADAPTED parameters
    dot.edge('Query_Data', 'Adapt_Gate', label='input', fontcolor='#009688')
    dot.edge('Adapt_Gate', 'Router', label='produces')
    
    dot.edge('Query_Data', 'Adapt_Experts', label='input', fontcolor='#009688')
    dot.edge('Adapt_Experts', 'Agg', label='expert outputs')
    
    dot.edge('Router', 'Agg', style='dashed', label='controls', fontcolor='#2E7D32')
    dot.edge('Agg', 'Prediction', penwidth='1.2')

    dot.render('fig3_meta_moe_full', cleanup=True)
    print("Generated: fig3_meta_moe_full.png")


# =================================================================
# Main Execution
# =================================================================
if __name__ == '__main__':
    print("Generating architecture diagrams...")
    try:
        create_sparse_moe()
        create_hierarchical_moe()
        create_meta_moe_full()
        print("\nSuccess! All diagrams generated correctly.")
    except graphviz.backend.ExecutableNotFound:
        print("\nERROR: Graphviz executable not found.")
        print("Please install Graphviz on your system (e.g., 'brew install graphviz' or 'apt-get install graphviz').")
        print("Just installing the python library is not enough.")