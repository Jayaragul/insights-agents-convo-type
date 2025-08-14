import os
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

class InteractiveCSVAnalyzer:
    def __init__(self):
        self.workspace = Path("./workspace")
        self.workspace.mkdir(exist_ok=True)
        
        # Setup directories
        for dir_name in ["reports", "visualizations", "conversations"]:
            (self.workspace / dir_name).mkdir(exist_ok=True)
        
        # Initialize LLM
        self.llm = LLM(
            model="gemini/gemini-1.5-pro",
            temperature=0.1,
            api_key=os.getenv("GOOGLE_API_KEY", "")
        )
        
        # Setup agents
        self.analyst_agent = Agent(
            role='Senior Data Analyst',
            goal='Analyze data and generate insights',
            backstory='Expert in statistical analysis and business intelligence',
            llm=self.llm
        )
        
        self.viz_agent = Agent(
            role='Data Visualization Specialist',
            goal='Create the most appropriate visualizations based on data and user needs',
            backstory='Expert in data visualization and dashboard design',
            llm=self.llm
        )
        
        self.conversation_agent = Agent(
            role='Conversation Manager',
            goal='Manage multi-turn conversations with the user about their data',
            backstory='Specializes in interactive data exploration and clarification',
            llm=self.llm
        )
        
        self.current_conversation = []
        self.conversation_file = None
        self.df = None
        self.csv_path = None

    def start_conversation(self, csv_path):
        """Initialize a new conversation"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.conversation_file = self.workspace / "conversations" / f"conversation_{timestamp}.json"
        
        # Load initial data
        try:
            self.df = pd.read_csv(csv_path)
            self.csv_path = csv_path
            
            # Initial greeting and data summary
            initial_summary = self._generate_data_summary()
            self._add_to_conversation("system", initial_summary)
            
            return initial_summary
        except Exception as e:
            error_msg = f"❌ Failed to load CSV file: {str(e)}"
            self._add_to_conversation("system", error_msg)
            return error_msg

    def continue_conversation(self, user_input):
        """Continue the conversation with user input"""
        if self.df is None:
            return "Please start a new conversation with a valid CSV file first."
            
        self._add_to_conversation("user", user_input)
        
        # Determine what kind of response is needed
        task = Task(
            description=f"""
            Based on the conversation history below, determine what the user needs:
            - If they're asking for specific analysis or visualizations, route to analyst
            - If they're asking general questions about the data, answer directly
            - If clarification is needed, ask follow-up questions
            
            Conversation History:
            {json.dumps(self.current_conversation[-5:], indent=2)}
            
            Current User Input: {user_input}
            
            Provide either:
            1. Direct answer to the question
            2. Request for clarification
            3. Specific analysis/visualization to perform
            
            Respond in clear, concise language.
            """,
            agent=self.conversation_agent,
            expected_output="Clear next steps for the conversation"
        )
        
        crew = Crew(
            agents=[self.conversation_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        try:
            response = str(crew.kickoff()).strip()
            self._add_to_conversation("system", response)
            
            # Check if we need to perform analysis
            if "visualization" in response.lower() or "analyze" in response.lower():
                analysis_results = self._perform_interactive_analysis(user_input)
                self._add_to_conversation("system", analysis_results)
                return analysis_results
            
            return response
        except Exception as e:
            error_msg = f"⚠️ Error processing your request: {str(e)}"
            self._add_to_conversation("system", error_msg)
            return error_msg

    def _perform_interactive_analysis(self, user_query):
        """Perform analysis based on user query"""
        try:
            # First generate the appropriate visualizations
            viz_paths = self._create_user_driven_visualizations(user_query)
            
            # Then generate insights
            analysis_results = self.perform_data_analysis(self.df)
            llm_insights = self._generate_insights_with_llm(analysis_results, user_query, viz_paths)
            
            # Format response
            response = f"ANALYSIS RESULTS FOR: {user_query}\n\n"
            response += llm_insights + "\n\n"
            response += f"Generated {len(viz_paths)} visualizations:\n"
            response += "\n".join([f"- {Path(p).stem.replace('_', ' ')}" for p in viz_paths])
            
            return response
        except Exception as e:
            return f"⚠️ Error during analysis: {str(e)}"

    def _create_user_driven_visualizations(self, user_query):
        """Create visualizations specifically tailored to user query"""
        viz_paths = []
        viz_dir = self.workspace / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # First get visualization recommendations from LLM
        task = Task(
            description=f"""
            Based on the user query below and the available data columns, recommend 3-5 specific visualizations that would best answer the user's question.
            
            User Query: {user_query}
            
            Available Data Columns:
            Numeric: {self.df.select_dtypes(include=['number']).columns.tolist()}
            Categorical: {self.df.select_dtypes(include=['object']).columns.tolist()}
            Date/Time: {[col for col in self.df.columns if 'date' in col.lower() or 'time' in col.lower()]}
            
            For each recommended visualization, provide STRICT JSON format with these fields:
            - "type": chart type (histogram, line, bar, scatter, box)
            - "x": x-axis variable
            - "y": y-axis variable (if applicable)
            - "title": chart title
            - "insight": what insight this will provide
            
            Example:
            {{
                "visualizations": [
                    {{
                        "type": "line",
                        "x": "date",
                        "y": "sales",
                        "title": "Sales Over Time",
                        "insight": "Shows sales trends and seasonality"
                    }},
                    {{
                        "type": "bar",
                        "x": "product_category",
                        "y": "revenue",
                        "title": "Revenue by Product Category",
                        "insight": "Compares performance across product categories"
                    }}
                ]
            }}
            
            Return ONLY the JSON object with a "visualizations" array, nothing else.
            """,
            agent=self.viz_agent,
            expected_output="JSON object containing visualization recommendations"
        )
        
        crew = Crew(
            agents=[self.viz_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        try:
            llm_response = str(crew.kickoff()).strip()
            
            # Clean the response to extract just the JSON portion
            if llm_response.startswith("```json"):
                llm_response = llm_response[7:-3].strip()
            elif llm_response.startswith("```"):
                llm_response = llm_response[3:-3].strip()
                
            response_data = json.loads(llm_response)
            recommendations = response_data.get("visualizations", [])
            
            # Now generate each recommended visualization
            for i, viz_spec in enumerate(recommendations[:5]):  # Limit to 5 visualizations
                try:
                    plt.figure(figsize=(10, 6))
                    
                    if viz_spec['type'] == 'histogram':
                        self.df[viz_spec['x']].hist()
                        plt.title(viz_spec.get('title', f"Distribution of {viz_spec['x']}"))
                        
                    elif viz_spec['type'] == 'bar':
                        if 'y' in viz_spec:
                            sns.barplot(x=viz_spec['x'], y=viz_spec['y'], data=self.df)
                            plt.title(viz_spec.get('title', f"{viz_spec['y']} by {viz_spec['x']}"))
                        else:
                            self.df[viz_spec['x']].value_counts().plot(kind='bar')
                            plt.title(viz_spec.get('title', f"Distribution of {viz_spec['x']}"))
                        
                    elif viz_spec['type'] == 'line':
                        if 'y' in viz_spec:
                            self.df.plot(x=viz_spec['x'], y=viz_spec['y'])
                            plt.title(viz_spec.get('title', f"{viz_spec['y']} over {viz_spec['x']}"))
                        else:
                            self.df[viz_spec['x']].plot()
                            plt.title(viz_spec.get('title', f"Trend of {viz_spec['x']}"))
                        
                    elif viz_spec['type'] == 'scatter':
                        plt.scatter(self.df[viz_spec['x']], self.df[viz_spec['y']])
                        plt.xlabel(viz_spec['x'])
                        plt.ylabel(viz_spec['y'])
                        plt.title(viz_spec.get('title', f"{viz_spec['x']} vs {viz_spec['y']}"))
                        
                    elif viz_spec['type'] == 'box':
                        sns.boxplot(x=viz_spec.get('x'), y=viz_spec['y'], data=self.df)
                        plt.title(viz_spec.get('title', f"Distribution of {viz_spec['y']} by {viz_spec.get('x', '')}"))
                    
                    path = str(viz_dir / f"viz_{i+1}_{viz_spec['type']}.png")
                    plt.savefig(path, bbox_inches='tight', dpi=300)
                    viz_paths.append(path)
                    plt.close()
                    
                except Exception as e:
                    print(f"⚠️ Failed to create visualization {viz_spec}: {e}")
                    continue
                    
        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to parse visualization recommendations: {e}")
            print(f"LLM Response: {llm_response}")
            viz_paths = self._create_default_visualizations()
        except Exception as e:
            print(f"⚠️ Unexpected error generating visualizations: {e}")
            viz_paths = self._create_default_visualizations()
            
        return viz_paths

    def _create_default_visualizations(self):
        """Create default visualizations when custom ones fail"""
        viz_paths = []
        viz_dir = self.workspace / "visualizations"
        
        # Simple histogram for first numeric column
        numeric_cols = self.df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            try:
                plt.figure(figsize=(10, 6))
                self.df[numeric_cols[0]].hist()
                plt.title(f"Distribution of {numeric_cols[0]}")
                path = str(viz_dir / "default_histogram.png")
                plt.savefig(path, bbox_inches='tight', dpi=300)
                viz_paths.append(path)
                plt.close()
            except Exception as e:
                print(f"⚠️ Failed to create default histogram: {e}")
        
        # Simple bar plot for first categorical column
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            try:
                plt.figure(figsize=(10, 6))
                self.df[categorical_cols[0]].value_counts().plot(kind='bar')
                plt.title(f"Distribution of {categorical_cols[0]}")
                path = str(viz_dir / "default_barplot.png")
                plt.savefig(path, bbox_inches='tight', dpi=300)
                viz_paths.append(path)
                plt.close()
            except Exception as e:
                print(f"⚠️ Failed to create default bar plot: {e}")
        
        return viz_paths

    def _generate_data_summary(self):
        """Generate initial data summary for conversation"""
        summary = f"""
        DATASET SUMMARY:
        
        File: {Path(self.csv_path).name}
        Records: {len(self.df):,}
        Variables: {len(self.df.columns)}
        
        Numeric Columns: {self.df.select_dtypes(include=['number']).columns.tolist()}
        Categorical Columns: {self.df.select_dtypes(include=['object']).columns.tolist()}
        Date/Time Columns: {[col for col in self.df.columns if 'date' in col.lower() or 'time' in col.lower()]}
        
        You can ask me to:
        - Analyze specific relationships
        - Create visualizations
        - Explain patterns in the data
        - Identify outliers or anomalies
        - Generate reports
        
        What would you like to explore first?
        """
        return summary.strip()

    def _add_to_conversation(self, role, content):
        """Add message to conversation history"""
        self.current_conversation.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        
        # Save conversation to file
        try:
            with open(self.conversation_file, 'w') as f:
                json.dump(self.current_conversation, f, indent=2)
        except Exception as e:
            print(f"⚠️ Failed to save conversation: {e}")

    def generate_final_report(self):
        """Generate final PDF report from conversation"""
        if not self.current_conversation:
            return "No conversation history to report."
            
        pdf_path = self.workspace / "reports" / f"conversation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        try:
            doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
            styles = getSampleStyleSheet()
            
            story = []
            story.append(Paragraph("Data Analysis Conversation Report", styles['Title']))
            story.append(Spacer(1, 12))
            
            # Add conversation history
            for msg in self.current_conversation:
                if msg['role'] == 'system':
                    style = styles['BodyText']
                elif msg['role'] == 'user':
                    style = styles['Italic']
                else:
                    style = styles['Normal']
                
                story.append(Paragraph(f"<b>{msg['role'].upper()}:</b> {msg['content']}", style))
                story.append(Spacer(1, 6))
            
            doc.build(story)
            return str(pdf_path)
        except Exception as e:
            return f"⚠️ Failed to generate report: {str(e)}"

    def perform_data_analysis(self, df):
        """Perform comprehensive data analysis and return results"""
        results = {
            "basic_info": {
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "columns": list(df.columns),
                "data_types": df.dtypes.to_dict()
            },
            "statistical_summary": {},
            "categorical_analysis": {},
            "missing_values": {col: int(count) for col, count in df.isnull().sum().items()},
            "correlations": {},
            "trends": {},
            "top_insights": []
        }
        
        # Statistical analysis for numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            desc_stats = df[numeric_cols].describe()
            results["statistical_summary"] = {
                col: {stat: float(value) if pd.notnull(value) else None 
                     for stat, value in desc_stats[col].items()}
                for col in desc_stats.columns
            }
            
            # Correlation analysis
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                results["correlations"] = {
                    col1: {col2: float(corr_val) if pd.notnull(corr_val) else None
                          for col2, corr_val in corr_matrix[col1].items()}
                    for col1 in corr_matrix.columns
                }
        
        # Categorical analysis
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if len(df[col].unique()) < 20:
                value_counts = df[col].value_counts().head(10)
                results["categorical_analysis"][col] = {
                    str(key): int(value) for key, value in value_counts.items()
                }
        
        # Trend analysis (if date column exists)
        date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        if date_cols and len(numeric_cols) > 0:
            date_col = date_cols[0]
            try:
                df_temp = df.copy()
                df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors='coerce')
                df_temp = df_temp.dropna(subset=[date_col])
                
                if len(df_temp) > 0:
                    for num_col in numeric_cols[:2]:
                        monthly_trend = df_temp.groupby(df_temp[date_col].dt.to_period('M'))[num_col].sum()
                        trend_dict = {str(period): value for period, value in monthly_trend.items()}
                        results["trends"][f"{num_col}_monthly"] = trend_dict
            except:
                pass
        
        # Generate top insights
        results["top_insights"] = self._extract_top_insights(df, results)
        
        return results
    
    def _extract_top_insights(self, df, results):
        """Extract key insights from the analysis"""
        insights = []
        
        insights.append(f"Dataset contains {len(df):,} records across {len(df.columns)} variables")
        
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            worst_col = missing_data.idxmax()
            insights.append(f"'{worst_col}' has the most missing values: {missing_data[worst_col]} ({missing_data[worst_col]/len(df)*100:.1f}%)")
        
        for col, values in results["categorical_analysis"].items():
            if values:
                top_category = max(values.keys(), key=lambda k: values[k])
                insights.append(f"Most common {col}: '{top_category}' ({values[top_category]} occurrences)")
        
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            for col in numeric_cols[:2]:
                col_max = df[col].max()
                col_min = df[col].min()
                col_mean = df[col].mean()
                insights.append(f"{col}: ranges from {col_min:,.2f} to {col_max:,.2f}, average {col_mean:,.2f}")
        
        return insights

    def _generate_insights_with_llm(self, analysis_results, user_query, viz_paths):
        """Send analysis results to LLM for insight generation"""
        formatted_results = f"""
        ANALYSIS RESULTS:
        
        Dataset Overview:
        - Total rows: {analysis_results['basic_info']['total_rows']:,}
        - Total columns: {analysis_results['basic_info']['total_columns']}
        - Columns: {', '.join(analysis_results['basic_info']['columns'])}
        
        Statistical Summary:
        {json.dumps(analysis_results['statistical_summary'], indent=2, default=str)}
        
        Categorical Analysis:
        {json.dumps(analysis_results['categorical_analysis'], indent=2)}
        
        Missing Values:
        {json.dumps(analysis_results['missing_values'], indent=2)}
        
        Key Insights Found:
        {chr(10).join('• ' + insight for insight in analysis_results['top_insights'])}
        
        Correlations:
        {json.dumps(analysis_results['correlations'], indent=2, default=str) if analysis_results['correlations'] else 'No correlations calculated'}
        
        Trends:
        {json.dumps(analysis_results['trends'], indent=2, default=str) if analysis_results['trends'] else 'No trends calculated'}
        
        Generated Visualizations:
        {', '.join([Path(p).stem.replace('_', ' ') for p in viz_paths])}
        """
        
        task = Task(
            description=f"""
            Based on the data analysis results below, provide a comprehensive business insights report.
            
            IMPORTANT: 
            - Format as plain text only (no markdown)
            - Reference the visualizations where appropriate
            - Focus on answering: {user_query}
            
            Analysis Results:
            {formatted_results}
            
            Provide insights in this structure:
            1. Key Findings (bullet points)
            2. Recommendations
            3. Data Quality Notes
            4. Next Steps
            """,
            agent=self.analyst_agent,
            expected_output="Professional insights report focused on user query"
        )
        
        crew = Crew(
            agents=[self.analyst_agent],
            tasks=[task],
            process=Process.sequential
        )
        
        result = crew.kickoff()
        return str(result).strip()

def main():
    """Interactive main function"""
    print("📊 Interactive CSV Analyzer with Multi-Turn Conversation")
    print("=" * 50)
    
    analyzer = InteractiveCSVAnalyzer()
    
    csv_path = input("📂 Enter CSV file path: ").strip()
    if not Path(csv_path).exists():
        print("❌ File not found!")
        return
    
    # Start conversation
    print("\n🚀 Loading data...")
    initial_response = analyzer.start_conversation(csv_path)
    print("\n" + initial_response + "\n")
    
    # Conversation loop
    while True:
        user_input = input("💬 You: ").strip()
        if user_input.lower() in ['exit', 'quit', 'done']:
            break
            
        print("\n🤖 Analyzing...")
        response = analyzer.continue_conversation(user_input)
        print("\n" + response + "\n")
    
    # Generate final report
    pdf_path = analyzer.generate_final_report()
    print(f"\n📄 Report saved: {pdf_path}")
    print("🎉 Analysis complete!")

if __name__ == "__main__":
    main()