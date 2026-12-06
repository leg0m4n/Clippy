import xml.etree.ElementTree as ET
import numpy as np

def create_skeleton_urdf(xml_path, urdf_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    urdf = ET.Element('robot', name='clippy_hand')
    # URDF requires a single global anchor
    ET.SubElement(urdf, 'link', name='world')

    def build_tree(body_elem, parent_name, parent_joint_pos):
        body_name = body_elem.attrib['name']
        
        # 1. Create the Link
        ET.SubElement(urdf, 'link', name=body_name)
        
        # 2. Create the Joint
        joint_elem = body_elem.find('joint')
        current_joint_pos = np.array([0.0, 0.0, 0.0])
        
        if joint_elem is not None:
            # Extract absolute MuJoCo pivot position
            pos_str = joint_elem.attrib.get('pos', '0 0 0')
            current_joint_pos = np.array([float(x) for x in pos_str.split()])
            axis_str = joint_elem.attrib.get('axis', '1 0 0')
            joint_name = joint_elem.attrib['name']
            
            # URDF Joint configuration
            joint = ET.SubElement(urdf, 'joint', name=joint_name, type='revolute')
            ET.SubElement(joint, 'parent', link=parent_name)
            ET.SubElement(joint, 'child', link=body_name)
            
            # URDF origin is the relative offset from the parent's pivot to this pivot
            rel_pos = current_joint_pos - parent_joint_pos
            ET.SubElement(joint, 'origin', xyz=f"{rel_pos[0]:.6f} {rel_pos[1]:.6f} {rel_pos[2]:.6f}", rpy="0 0 0")
            ET.SubElement(joint, 'axis', xyz=axis_str)
            ET.SubElement(joint, 'limit', lower="-1.57", upper="1.57", effort="10", velocity="10")
        else:
            # Fixed joint for base links connecting to the world anchor
            joint = ET.SubElement(urdf, 'joint', name=f"{body_name}_fixed", type='fixed')
            ET.SubElement(joint, 'parent', link=parent_name)
            ET.SubElement(joint, 'child', link=body_name)
            ET.SubElement(joint, 'origin', xyz="0 0 0", rpy="0 0 0")
            
        # 3. Recurse down the fingers
        for child in body_elem.findall('body'):
            build_tree(child, body_name, current_joint_pos)

    # Parse starting from the worldbody
    worldbody = root.find('worldbody')
    if worldbody is not None:
        for body in worldbody.findall('body'):
            build_tree(body, 'world', np.array([0.0, 0.0, 0.0]))

    # Format and save the file
    import xml.dom.minidom
    xml_str = xml.dom.minidom.parseString(ET.tostring(urdf)).toprettyxml(indent="  ")
    with open(urdf_path, "w") as f:
        f.write(xml_str)
    print(f"Success! Generated URDF at: {urdf_path}")

if __name__ == "__main__":
    create_skeleton_urdf("mujoco_demo/robot.xml", "mujoco_demo/robot.urdf")