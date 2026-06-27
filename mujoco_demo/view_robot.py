# Save this as view_robot.py in the same folder as your robot.xml
import mujoco
import mujoco.viewer

def main():
    # Load the model from XML file
    try:
        model = mujoco.MjModel.from_xml_path("robot.xml")
        data = mujoco.MjData(model)
        
        # Launch the viewer
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # Simulate and render
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()
