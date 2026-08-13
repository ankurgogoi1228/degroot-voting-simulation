import streamlit as st
import networkx as nx
import plotly.graph_objects as go
import voting_simulation as vs
import plotly.express as px
import pandas as pd

# Helper function to convert numerical scores to "a > b > c" format
def get_ordinal_rankings(X, candidates):
    rankings = []
    for row in X:
        scored_cands = sorted(zip(candidates, row), key=lambda x: x[1], reverse=True)
        ranking_str = " > ".join([c for c, score in scored_cands])
        rankings.append(ranking_str)
    return rankings

st.set_page_config(page_title="DeGroot-PSR Voting Matrix", layout="wide")

st.title("DeGroot Voter Communication Simulation")
st.markdown("Observe how decentralized communication alters the numerical belief matrix and flips the Borda count winner over continuous iterations.")

# Setup a trigger in session state so we can search from multiple buttons
if 'trigger_search' not in st.session_state:
    st.session_state['trigger_search'] = False

# Sidebar for controls
with st.sidebar:
    st.header("Simulation Parameters")
    n = st.number_input("Number of Voters (n)", min_value=3, max_value=12, value=5)
    m = st.number_input("Number of Candidates (m)", min_value=2, max_value=8, value=3)
    
    st.divider()
    
    # --- NEW: User explicitly chooses the network type ---
    network_preference = st.radio(
        "Network Topology Preference:",
        ["Any", "Fully Connected (All nodes)", "Fragmented (Must have isolated nodes)"]
    )
    
    st.write("")
    if st.button("Search for Winner Flip", type="primary"):
        st.session_state['trigger_search'] = True

# Execute Search Logic
if st.session_state['trigger_search']:
    st.session_state['trigger_search'] = False
    
    with st.spinner("Simulating profiles and matching your topology choice. This might take a moment..."):
        candidates = vs.parse_candidates(m)
        found_result = None
        
        # Increased to 100 attempts to make finding specific topology constraints easier
        for profile_attempt in range(100):
            X0, margin = vs.generate_close_profile(n, m, candidates)
            for epsilon in [0.0, 0.05, 0.1]:
                result = vs.try_winner_flip(X0, candidates, n, m, epsilon)
                if result:
                    # Enforce the user's Network Topology Preference
                    G_temp = nx.Graph()
                    G_temp.add_nodes_from(range(n))
                    G_temp.add_edges_from(result['edges'])
                    has_isolated = any(deg == 0 for _, deg in G_temp.degree())
                    
                    if network_preference == "Fully Connected (All nodes)" and has_isolated:
                        continue # Skip this one and keep searching
                        
                    if network_preference == "Fragmented (Must have isolated nodes)" and not has_isolated:
                        continue # Skip this one and keep searching
                    
                    found_result = result
                    break
            if found_result:
                break
                
        if found_result:
            st.session_state['result'] = found_result
            st.session_state['n'] = n
            st.session_state['candidates'] = candidates
            
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from(found_result['edges'])
            st.session_state['pos'] = nx.spring_layout(G, seed=42)
            st.session_state['G'] = G
        else:
            st.warning(f"Could not find a winner flip matching the '{network_preference}' constraint in this batch. Try clicking Search again!")
            if 'result' in st.session_state:
                del st.session_state['result']

# Render Visualization
if 'result' in st.session_state:
    st.divider()
    result = st.session_state['result']
    n = st.session_state['n']
    candidates = st.session_state['candidates']
    X_hist = result['X_history']
    pos = st.session_state['pos']
    G = st.session_state['G']
    flip_iteration = result['flip_iteration']
    
    # Explicitly check for isolated nodes to update the success message
    has_isolated = any(deg == 0 for _, deg in G.degree())
    if not has_isolated:
        network_msg = "Connected by all nodes"
    else:
        network_msg = "Connected but there is also isolated node"
    
    st.success(f"**Network flip found!** ({network_msg})")
    
    if st.button("🔄 Generate Another Profile Option & Network Scenario", use_container_width=True):
        st.session_state['trigger_search'] = True
        st.rerun()
        
    st.write("")

    colors = px.colors.qualitative.Plotly
    cand_colors = {cand: colors[i % len(colors)] for i, cand in enumerate(candidates)}
    
    col1, col2 = st.columns([1.2, 2.5])
    
    with col1:
        st.subheader("Information Flow Timeline")
        
        st.info(f"⏳ Communication takes time to propagate. The winner definitively flips to **{result['fin_winner']}** at exactly **Iteration {flip_iteration}**.")
        
        iteration = st.slider("Select Iteration (t)", 0, result['iterations'], value=flip_iteration)
        
        init_X = X_hist[0]
        init_scores = vs.aggregate_scores(init_X, n, len(candidates))
        init_winner = result['init_winner']
        
        current_X = X_hist[iteration]
        current_scores = vs.aggregate_scores(current_X, n, len(candidates))
        current_winner, _ = vs.compute_winner(current_scores, candidates)
        
        st.markdown("### Election Status")
        st.write(f"🏆 **Initial Winner (t=0):** {init_winner}")
        st.write(f"🏆 **Winner at (t={iteration}):** {current_winner}")
        
        st.markdown("### Aggregate Borda Scores")
        df_scores = pd.DataFrame({
            "Candidate": candidates,
            "Initial Score (t=0)": [f"{s:.4f}" for s in init_scores],
            f"Score at (t={iteration})": [f"{s:.4f}" for s in current_scores]
        })
        st.dataframe(df_scores, hide_index=True, use_container_width=True)

        st.markdown(f"### Voter Preference Profile (t={iteration})")
        current_rankings = get_ordinal_rankings(current_X, candidates)
        
        df_profile = pd.DataFrame(current_X, columns=candidates)
        df_profile.insert(0, "Ranking", current_rankings)
        df_profile.index = [f"Voter {i+1}" for i in range(n)]
        
        st.dataframe(
            df_profile.style.highlight_max(axis=1, subset=candidates, color='rgba(0, 200, 0, 0.2)'),
            use_container_width=True
        )

    with col2:
        st.info("🎨 **Color Guide:** A voter's node color represents their **current #1 preferred candidate**. \n\n🔗 **Network Guide:** Connected voters share information and are joined by a solid **undirected line**. Isolated voters have no lines and cannot communicate with anyone.")

        legend_html = "<div style='display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 15px; justify-content: center;'>"
        for cand, color in cand_colors.items():
            legend_html += f"<div style='display: flex; align-items: center;'><div style='width: 15px; height: 15px; background-color: {color}; border-radius: 50%; margin-right: 8px;'></div><b>Candidate {cand}</b></div>"
        legend_html += "</div>"
        st.markdown(legend_html, unsafe_allow_html=True)

        edge_x, edge_y = [], []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
        edges_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=3, color='#555'), 
            hoverinfo='none', mode='lines'
        )
        
        node_x, node_y, node_colors, node_text = [], [], [], []
        
        for i in range(n):
            node_x.append(pos[i][0])
            node_y.append(pos[i][1])
            
            voter_beliefs = current_X[i]
            preferred_idx = voter_beliefs.index(max(voter_beliefs))
            preferred_cand = candidates[preferred_idx]
            
            node_colors.append(cand_colors[preferred_cand])
            
            is_isolated = "Yes" if G.degree[i] == 0 else "No"
            node_text.append(f"Voter {i+1}<br>Prefers: {preferred_cand}<br>Isolated: {is_isolated}")
            
        node_trace = go.Scatter(
            x=node_x, y=node_y, mode='markers+text',
            text=[f"Voter {i+1}" for i in range(n)],
            textposition="top center",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(size=45, color=node_colors, line=dict(width=3, color='black'))
        )
        
        fig = go.Figure(data=[edges_trace, node_trace],
                     layout=go.Layout(
                        title=dict(text=f"Network State at t={iteration}", font=dict(size=18)),
                        showlegend=False, hovermode='closest',
                        margin=dict(b=20,l=5,r=5,t=50),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        height=600
                     ))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Communication Network Deep Dive")
    tab1, tab2, tab3 = st.tabs(["Endogenous Trust Matrix (W)", "Game-Theoretic Values", "Export Data"])
    
    with tab1:
        st.markdown("The **DeGroot Trust Matrix ($W$)**. Notice how isolated nodes have a 1.0 on their diagonal!")
        df_W = pd.DataFrame(result['W'], columns=[f"To V{i+1}" for i in range(n)], index=[f"From V{i+1}" for i in range(n)])
        st.dataframe(df_W.style.background_gradient(cmap='Blues', axis=None).format("{:.3f}"), use_container_width=True)
        
    with tab2:
        df_game = pd.DataFrame({
            "Voter Node": [f"Voter {i+1}" for i in range(n)],
            "Myerson Value (Y_i)": result['Y'],
            "Structural Capacity (D_i)": result['D']
        })
        st.dataframe(df_game.style.format({"Myerson Value (Y_i)": "{:.4f}", "Structural Capacity (D_i)": "{:.4f}"}), hide_index=True)
        
    with tab3:
        csv_w = df_W.to_csv().encode('utf-8')
        st.download_button("Download Trust Matrix (W) as CSV", csv_w, 'degroot_trust_matrix_W.csv', 'text/csv')