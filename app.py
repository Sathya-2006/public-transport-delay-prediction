
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Public Transport Intelligence",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "Processed",
    "transport_delays_featured.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "transport_delay_model.pkl"
)

# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )
    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    model = load_model()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


TARGET = "actual_arrival_delay_min"


# ==========================================
# 4. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        color: #172B4D;
        font-size: 30px;
        font-weight: 750;
    }

    .subtitle {
        color: #718096;
        font-size: 14px;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E7ECF3;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🚌 PT Insight")
st.sidebar.caption("Public Transport Intelligence")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Delay Analytics",
        "Delay Prediction",
        "Recent Records"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("Random Forest Model")


# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.markdown(
        '<p class="main-title">Dashboard Overview</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Public transport performance at a glance</p>',
        unsafe_allow_html=True
    )

    total_trips = len(df)

    avg_delay = df[TARGET].mean()

    delayed_trips = (
        df[TARGET] > 0
    ).sum()

    on_time_trips = (
        df[TARGET] == 0
    ).sum()

    early_trips = (
        df[TARGET] < 0
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Trips",
        f"{total_trips:,}"
    )

    col2.metric(
        "Average Delay",
        f"{avg_delay:.2f} min"
    )

    col3.metric(
        "Delayed Trips",
        f"{delayed_trips:,}"
    )

    col4.metric(
        "On-Time Trips",
        f"{on_time_trips:,}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Average Delay by Transport")

        transport_delay = (
            df.groupby("transport_type")[TARGET]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(transport_delay)

    with right:

        st.subheader("Average Delay by Weather")

        weather_delay = (
            df.groupby("weather_condition")[TARGET]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(weather_delay)

    st.subheader("Trip Status Distribution")

    status_data = pd.DataFrame({
        "Trip Status": [
            "Delayed",
            "On Time",
            "Early"
        ],
        "Number of Trips": [
            delayed_trips,
            on_time_trips,
            early_trips
        ]
    }).set_index("Trip Status")

    st.bar_chart(status_data)

    st.subheader("Latest Transport Records")

    st.dataframe(
        df[
            [
                "trip_id",
                "transport_type",
                "route_id",
                "origin_station",
                "destination_station",
                TARGET
            ]
        ].tail(10),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 7. DELAY ANALYTICS
# ==========================================

elif page == "Delay Analytics":

    st.title("Delay Analytics")

    st.caption(
        "Explore transport delay patterns using interactive filters."
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_transport = st.selectbox(
            "Select Transport Type",
            ["All"] + sorted(
                df["transport_type"].dropna().unique().tolist()
            )
        )

    with col2:

        selected_weather = st.selectbox(
            "Select Weather",
            ["All"] + sorted(
                df["weather_condition"].dropna().unique().tolist()
            )
        )

    filtered_df = df.copy()

    if selected_transport != "All":

        filtered_df = filtered_df[
            filtered_df["transport_type"] == selected_transport
        ]

    if selected_weather != "All":

        filtered_df = filtered_df[
            filtered_df["weather_condition"] == selected_weather
        ]

    if filtered_df.empty:

        st.warning(
            "No records found for the selected filters."
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Trips",
            f"{len(filtered_df):,}"
        )

        col2.metric(
            "Average Delay",
            f"{filtered_df[TARGET].mean():.2f} min"
        )

        col3.metric(
            "Maximum Delay",
            f"{filtered_df[TARGET].max():.0f} min"
        )

        col4.metric(
            "Delayed Trips",
            f"{(filtered_df[TARGET] > 0).sum():,}"
        )

        st.divider()

        # Route-wise analysis
        st.subheader("Average Delay by Route")

        route_delay = (
            filtered_df.groupby("route_id")[TARGET]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(route_delay)

        # Delay distribution
        st.subheader("Delay Distribution")

        delay_distribution = (
            filtered_df[TARGET]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(delay_distribution)

        st.caption(
            "Negative delay values indicate early arrivals."
        )

        # Hour-wise analysis
        st.subheader("Average Delay by Hour")

        hourly_delay = (
            filtered_df.groupby("hour")[TARGET]
            .mean()
            .sort_index()
        )

        st.line_chart(hourly_delay)

        # Weekday analysis
        st.subheader("Average Delay by Day of Week")

        weekday_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        weekday_delay = (
            filtered_df.groupby("day_of_week")[TARGET]
            .mean()
            .reindex(weekday_order)
            .dropna()
        )

        st.bar_chart(weekday_delay)


# ==========================================
# 8. DELAY PREDICTION
# ==========================================

elif page == "Delay Prediction":

    st.title("Transport Delay Prediction")

    st.caption(
        "Predict estimated arrival delay using the trained Random Forest model."
    )

    st.info(
        "Enter trip, weather, traffic and time information "
        "to estimate arrival delay."
    )

    # Categorical options
    transport_options = sorted(
        df["transport_type"].dropna().unique()
    )

    route_options = sorted(
        df["route_id"].dropna().unique()
    )

    station_options = sorted(
        set(df["origin_station"].dropna().unique())
        | set(df["destination_station"].dropna().unique())
    )

    weather_options = sorted(
        df["weather_condition"].dropna().unique()
    )

    season_options = sorted(
        df["season"].dropna().unique()
    )

    weekday_options = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    # Calculate category medians from training data
    temperature_category_medians = (
        df.groupby("temperature_category")["temperature_C"]
        .median()
    )

    with st.form("prediction_form"):

        st.subheader("Trip Information")

        col1, col2 = st.columns(2)

        with col1:

            transport_type = st.selectbox(
                "Transport Type",
                transport_options
            )

            route_id = st.selectbox(
                "Route",
                route_options
            )

            origin_station = st.selectbox(
                "Origin Station",
                station_options
            )

        with col2:

            destination_station = st.selectbox(
                "Destination Station",
                station_options
            )

            weather_condition = st.selectbox(
                "Weather Condition",
                weather_options
            )

            season = st.selectbox(
                "Season",
                season_options
            )

        st.divider()

        st.subheader("Environmental Conditions")

        col1, col2, col3 = st.columns(3)

        with col1:

            temperature_C = st.number_input(
                "Temperature (°C)",
                min_value=-5.0,
                max_value=35.0,
                value=25.0,
                step=0.5
            )

            humidity_percent = st.slider(
                "Humidity (%)",
                30,
                99,
                60
            )

        with col2:

            wind_speed_kmh = st.slider(
                "Wind Speed (km/h)",
                0,
                59,
                10
            )

            precipitation_mm = st.number_input(
                "Precipitation (mm)",
                0.0,
                20.0,
                0.0,
                step=0.5
            )

        with col3:

            event_attendance_est = st.number_input(
                "Event Attendance Estimate",
                min_value=0,
                max_value=50000,
                value=0,
                step=500
            )

            traffic_congestion_index = st.slider(
                "Traffic Congestion Index",
                0,
                99,
                40
            )

        st.divider()

        st.subheader("Time Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            day_of_week = st.selectbox(
                "Day of Week",
                weekday_options
            )

            month = 1

            st.text_input(
                "Month",
                value="January (dataset month)",
                disabled=True
            )

        with col2:

            hour = st.slider(
                "Hour of Day",
                0,
                23,
                9
            )

            holiday = st.selectbox(
                "Holiday",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

        with col3:

            is_weekend = st.selectbox(
                "Weekend",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

        col1, col2 = st.columns(2)

        with col1:

            peak_hour = st.selectbox(
                "Peak Hour",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

        with col2:

            is_raining = st.selectbox(
                "Is it Raining?",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

        submitted = st.form_submit_button(
            "Predict Arrival Delay",
            use_container_width=True
        )

    if submitted:

        # Automatically derive temperature category
        temperature_category = (
            temperature_category_medians - temperature_C
        ).abs().idxmin()

        st.caption(
            f"Automatically selected temperature category: "
            f"**{temperature_category}**"
        )

        # Prepare exactly the 20 model input features
        input_data = pd.DataFrame([{

            "transport_type": transport_type,
            "route_id": route_id,
            "origin_station": origin_station,
            "destination_station": destination_station,
            "weather_condition": weather_condition,
            "temperature_C": temperature_C,
            "temperature_category": temperature_category,
            "humidity_percent": humidity_percent,
            "wind_speed_kmh": wind_speed_kmh,
            "precipitation_mm": precipitation_mm,
            "event_attendance_est": event_attendance_est,
            "traffic_congestion_index": traffic_congestion_index,
            "holiday": holiday,
            "season": season,
            "day_of_week": day_of_week,
            "month": month,
            "is_weekend": is_weekend,
            "hour": hour,
            "peak_hour": peak_hour,
            "is_raining": is_raining

        }])

        try:

            prediction = model.predict(input_data)[0]

            st.divider()

            st.subheader("Prediction Result")

            if prediction > 0:

                st.warning(
                    f"Estimated arrival delay: "
                    f"{prediction:.2f} minutes"
                )

            elif prediction < 0:

                st.success(
                    f"Estimated early arrival: "
                    f"{abs(prediction):.2f} minutes"
                )

            else:

                st.success(
                    "Estimated arrival: On time"
                )

            st.caption(
                "This is a model estimate, not a guaranteed arrival time. "
                "The model's test MAE is approximately 8.07 minutes."
            )

            with st.expander("View model input details"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ==========================================
# 9. RECENT RECORDS
# ==========================================

elif page == "Recent Records":

    st.title("Recent Transport Records")

    st.caption(
        "Browse and download the transport dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        record_transport = st.selectbox(
            "Filter by Transport",
            ["All"] + sorted(
                df["transport_type"].dropna().unique().tolist()
            )
        )

    with col2:

        record_status = st.selectbox(
            "Filter by Trip Status",
            [
                "All",
                "Delayed",
                "On Time",
                "Early"
            ]
        )

    records_df = df.copy()

    if record_transport != "All":

        records_df = records_df[
            records_df["transport_type"] == record_transport
        ]

    if record_status == "Delayed":

        records_df = records_df[
            records_df[TARGET] > 0
        ]

    elif record_status == "On Time":

        records_df = records_df[
            records_df[TARGET] == 0
        ]

    elif record_status == "Early":

        records_df = records_df[
            records_df[TARGET] < 0
        ]

    st.metric(
        "Matching Records",
        f"{len(records_df):,}"
    )

    st.dataframe(
        records_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = records_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Records as CSV",
        data=csv_data,
        file_name="transport_records.csv",
        mime="text/csv"
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Public Transport Intelligence | "
    "Machine Learning Project | "
    "Random Forest Regression"
)
