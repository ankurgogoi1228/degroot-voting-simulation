import streamlit as st
import networkx as nx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import voting_simulation as vs
import plotly.express as px
import pandas as pd

def get_ordinal_rankings(X, candidates):
    rankings = []
    for row in X:
        scored_cands = sorted(zip(candidates, row), key=lambda x: x[1], reverse=True)
        ranking_str = " > ".join([c for c, score in scored_cands])
        rankings.append(ranking_str)
    return rankings

def get_aggregate_ranking(scores, candidates):
    """Calculates the overall aggregate ranking string (e.g., a > b > c)"""
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return " > ".join([c for c, s in ranked])

st.set_page_config(page_title="Directed DeGroot-PSR Voting", layout="wide")
st.title("Directed DeGroot-PSR Endogenous Attention Simulation")
st.markdown("Observe how **directed** decentralized communication alters opinions based on preference alignment, and flips the election winner over continuous iterations.")

if 'trigger_search' not in st.session_state:
    st.session_state['trigger_search'] = False

with st.sidebar:
    st.header("Simulation Parameters")
    n = st.number_input("Number of Voters (n)", min_value=3, max_value=12, value=5)
    m = st.number_input("Number of Candidates (m)", min_value=2, max_value=8, value=3)
    
    st.divider()
    
    psr_rule = st.selectbox(
        "Positional Scoring Rule:",
        ["Borda Count", "Plurality", "Anti plurality", "Dowdall", "Custom"]
    )
    
    custom_weights = None
    if psr_rule == "Custom":
        custom_str = st.text_input("Enter custom weights (comma separated, descending)", "10, 5, 1")
        try:
            custom_weights = [float(x.strip()) for x in custom_str.split(",")]
            if len(custom_weights) != m:
                st.warning(f"Please enter exactly {m} weights.")
        except:
            st.error("Invalid custom weights format.")
            
    p_weights = vs.get_psr_weights(m, psr_rule, custom_weights)
    st.caption(f"**Normalized Weight Vector:** {[round(x, 3) for x in p_weights]}")
    
    st.divider()
    network_preference = st.radio(
        "Directed Network Topology:",
        ["Any", "Fully Connected (All nodes)", "Fragmented (Must have isolated nodes)"]
    )
    
    if st.button("Search for Winner Flip", type="primary"):
        st.session_state['trigger_search'] = True

if st.session_state['trigger_search']:
    st.session_state['trigger_search'] = False
    
    with st.spinner("Simulating profiles and computing Shapley reachability games. This might take a moment..."):
        candidates = vs.parse_candidates(m)
        found_result = None
        
        for profile_attempt in range(50):
            X0, margin = vs.generate_close_profile_directed(n, m, candidates, p_weights)
            result = vs.try_winner_flip_directed(X0, candidates, n, m, p_weights, network_preference)
            if result:
                found_result = result
                break
                
        if found_result:
            st.session_state['result'] = found_result
            st.session_state['n'] = n
            st.session_state['candidates'] = candidates
            st.session_state['p_weights'] = p_weights
            
            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            G.add_edges_from(found_result['edges'])
            st.session_state['pos'] = nx.spring_layout(G, seed=42)
            st.session_state['G'] = G
        else:
            st.warning("Could not find a winner flip matching the constraints. Try clicking Search again!")
            if 'result' in st.session_state:
                del st.session_state['result']

if 'result' in st.session_state:
    st.divider()
    result = st.session_state['result']
    n = st.session_state['n']
    candidates = st.session_state['candidates']
    X_hist = result['X_history']
    pos = st.session_state['pos']
    G = st.session_state['G']
    T = result['T']
    flip_iteration = result['flip_iteration']
    total_iterations = result['iterations']
    
    # Calculate initial and final aggregate rankings
    init_ranking = get_aggregate_ranking(result['init_scores'], candidates)
    fin_ranking = get_aggregate_ranking(result['fin_scores'], candidates)

    # --- SECTION 1: Summary Dashboard ---
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("🔄 Total Iterations", total_iterations, delta="Convergence Reached", delta_color="normal")
    col_b.metric("⚡ Flip Iteration", f"t = {flip_iteration}", delta=f"Winner changes at step {flip_iteration}", delta_color="inverse")
    col_c.metric(f"🏁 Initial State (t=0)", result['init_winner'], delta=f"Ranking: {init_ranking}", delta_color="off")
    col_d.metric(f"🏆 Final State (t={total_iterations})", result['fin_winner'], delta=f"Ranking: {fin_ranking}", delta_color="off")

    st.write("")
    if st.button("Generate Another Scenario", use_container_width=True):
        st.session_state['trigger_search'] = True
        st.rerun()
    st.divider()

    colors = px.colors.qualitative.Plotly
    cand_colors = {cand: colors[i % len(colors)] for i, cand in enumerate(candidates)}
    
    # --- SECTION 2: Detailed Visualizations ---
    col1, col2 = st.columns([1.1, 2.9])
    
    with col1:
        st.subheader("Score Trajectory")
        st.info("Mathematical crossover of aggregate scores.")
        
        df_lines = []
        for t_idx, X_state in enumerate(X_hist):
            scores = vs.aggregate_scores(X_state, n, len(candidates))
            for c_idx, cand in enumerate(candidates):
                df_lines.append({"Iteration": t_idx, "Candidate": cand, "Score": scores[c_idx]})
                
        df_line_chart = pd.DataFrame(df_lines)
        fig_line = px.line(df_line_chart, x="Iteration", y="Score", color="Candidate", 
                           color_discrete_map=cand_colors, markers=True)
        fig_line.add_vline(x=flip_iteration, line_dash="dash", line_color="red", 
                           annotation_text=f"Flip (t={flip_iteration})", annotation_position="top left")
        fig_line.update_layout(height=450, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_line, use_container_width=True)

    with col2:
        st.subheader("Interactive Graph & Matrix Sync")
        
        fig = make_subplots(
            rows=1, cols=2,
            column_widths=[0.55, 0.45],
            specs=[[{"type": "xy"}, {"type": "table"}]],
            horizontal_spacing=0.02
        )
        
        for cand in candidates:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode='markers',
                marker=dict(size=15, color=cand_colors[cand]),
                name=f"Prefers {cand}", showlegend=True
            ), row=1, col=1)
            
        def get_table_colors(t):
            fill_colors = [['#f0f2f6'] * n] 
            font_colors = [['#000000'] * n] 
            for j, cand in enumerate(candidates):
                col_fill, col_font = [], []
                for i in range(n):
                    voter_beliefs = X_hist[t][i]
                    if j == voter_beliefs.index(max(voter_beliefs)):
                        col_fill.append(cand_colors[cand])
                        col_font.append('white') 
                    else:
                        col_fill.append('white')
                        col_font.append('black') 
                fill_colors.append(col_fill)
                font_colors.append(col_font)
            return fill_colors, font_colors

        frames = []
        for t in range(len(X_hist)):
            node_x, node_y, node_colors, node_text = [], [], [], []
            
            # Nodes
            for i in range(n):
                node_x.append(pos[i][0])
                node_y.append(pos[i][1])
                voter_beliefs = X_hist[t][i]
                pref_cand = candidates[voter_beliefs.index(max(voter_beliefs))]
                node_colors.append(cand_colors[pref_cand])
                node_text.append(f"<b>Voter {i+1}</b><br>Prefers: {pref_cand}")
                
            # Arrows
            frame_annotations = []
            for u, v in G.edges():
                frame_annotations.append(dict(
                    ax=pos[v][0], ay=pos[v][1], 
                    x=pos[u][0], y=pos[u][1],   
                    axref='x1', ayref='y1', xref='x1', yref='y1', 
                    showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=2.0,
                    arrowcolor='white', standoff=25, startstandoff=25, opacity=0.95
                ))

            # Dynamic Status Badge (Winner & Ranking at this specific 't')
            t_scores = vs.aggregate_scores(X_hist[t], n, len(candidates))
            t_winner, _ = vs.compute_winner(t_scores, candidates)
            t_ranking = get_aggregate_ranking(t_scores, candidates)
            
            frame_annotations.append(dict(
                text=f"📊 <b>Iteration:</b> {t} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Winner:</b> {t_winner} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Ranking:</b> {t_ranking}",
                x=0.5, y=1.12, xref="paper", yref="paper",
                showarrow=False, font=dict(size=14, color="white"),
                bgcolor="#1E1E1E", bordercolor="gray", borderwidth=1, borderpad=6
            ))

            # Matrix Table
            table_values = [[f"V{i+1}" for i in range(n)]]
            for j, cand in enumerate(candidates):
                table_values.append([f"{X_hist[t][i][j]:.4f}" for i in range(n)])
                
            fill_colors, font_colors = get_table_colors(t)

            frame = go.Frame(
                data=[
                    go.Scatter(
                        x=node_x, y=node_y, mode='markers+text',
                        text=[f"<b>V{i+1}</b>" for i in range(n)],
                        textfont=dict(color='white', size=14), # FIXED: Removed weight='bold'
                        textposition="middle center",
                        hovertext=node_text, hoverinfo="text",
                        marker=dict(size=45, color=node_colors, line=dict(width=3, color='#333')),
                        showlegend=False
                    ),
                    go.Table(
                        header=dict(
                            values=["<b>Voter</b>"] + [f"<b>{c}</b>" for c in candidates],
                            fill_color='#262730', font=dict(color='white', size=14), align='center'
                        ),
                        cells=dict(
                            values=table_values, fill_color=fill_colors,
                            font=dict(color=font_colors, size=13),
                            align='center', height=30
                        )
                    )
                ],
                traces=[0, len(candidates) + 1], 
                layout=go.Layout(annotations=frame_annotations),
                name=f"t{t}"
            )
            frames.append(frame)
            
            # Draw Base Frame (t=0)
            if t == 0:
                fig.add_trace(go.Scatter(
                    x=node_x, y=node_y, mode='markers+text',
                    text=[f"<b>V{i+1}</b>" for i in range(n)], 
                    textfont=dict(color='white', size=14), # FIXED: Removed weight='bold'
                    textposition="middle center",
                    hovertext=node_text, hoverinfo="text",
                    marker=dict(size=45, color=node_colors, line=dict(width=3, color='#333')),
                    showlegend=False
                ), row=1, col=1)
                
                fig.add_trace(go.Table(
                    header=dict(
                        values=["<b>Voter</b>"] + [f"<b>{c}</b>" for c in candidates],
                        fill_color='#262730', font=dict(color='white', size=14), align='center'
                    ),
                    cells=dict(
                        values=table_values, fill_color=fill_colors,
                        font=dict(color=font_colors, size=13),
                        align='center', height=30
                    )
                ), row=1, col=2)
                
                fig.update_layout(annotations=frame_annotations)

        fig.frames = frames

        fig.update_layout(
            updatemenus=[dict(
                type="buttons", showactive=False, direction="left",
                x=0.0, xanchor="left", y=1.2, yanchor="top",
                buttons=[
                    dict(
                        label="▶ Play Synced Animation", method="animate",
                        args=[None, dict(frame=dict(duration=1200, redraw=True), 
                                         transition=dict(duration=600, easing="quadratic-in-out"),
                                         fromcurrent=False, mode="immediate")]
                    ),
                    dict(
                        label="⏸ Pause", method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]
                    )
                ]
            )],
            sliders=[dict(
                steps=[dict(method='animate', 
                            args=[[f"t{t}"], dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))], 
                            label=f"t={t}") for t in range(len(X_hist))],
                active=0, transition=dict(duration=0), 
                x=0.0, xanchor="left", y=-0.05, yanchor="top"
            )],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=600, 
            legend=dict(title="Preferences", orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1.0),
            margin=dict(l=0, r=0, t=80, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- SECTION 3: Detailed Voter Preference Profiles ---
    st.markdown("---")
    st.subheader("📋 Detailed Voter Preference Profiles")
    st.write("Compare each voter's initial ordinal ranking with their ranking at a specific iteration.")
    
    # Streamlit Slider for inspecting profiles independently of the animation above
    inspect_t = st.slider("Select Iteration (t) for Profile Inspection:", 0, total_iterations, value=flip_iteration, key="profile_inspection")
    
    init_rankings = get_ordinal_rankings(X_hist[0], candidates)
    curr_rankings = get_ordinal_rankings(X_hist[inspect_t], candidates)
    
    df_profiles = pd.DataFrame({
        "Voter Node": [f"Voter {i+1}" for i in range(n)],
        "Initial Preference (t=0)": init_rankings,
        f"Preference at (t={inspect_t})": curr_rankings
    })
    
    st.dataframe(df_profiles, hide_index=True, use_container_width=True)

    # --- SECTION 4: Raw Mathematical Matrices ---
    st.markdown("---")
    st.subheader("Raw Underlying Matrices")
    tab1, tab2 = st.tabs(["Trust Matrix (T)", "Preference Alignment Matrix (S)"])
    with tab1:
        df_T = pd.DataFrame(result['T'], columns=[f"To V{i+1}" for i in range(n)], index=[f"From V{i+1}" for i in range(n)])
        st.dataframe(df_T.style.format("{:.4f}"), use_container_width=True)
    with tab2:
        df_s = pd.DataFrame(result['s'], columns=[f"V{i+1}" for i in range(n)], index=[f"V{i+1}" for i in range(n)])
        st.dataframe(df_s.style.format("{:.4f}"), use_container_width=True)
