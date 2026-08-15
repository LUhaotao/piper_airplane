import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import os

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path = os.path.join( "/workspace/airplane/assets/piper/piper" , "piper.usd" ),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions= False,
            solver_position_iteration_count=4.0,
            solver_velocity_iteration_count=4.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0), 
        joint_pos={ ".*": 0.0 },
        joint_vel={ ".*": 0.0 }
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
           "joint_actuator": ImplicitActuatorCfg(
               joint_names_expr=["joint[1-6]"],
               effort_limit_sim={"joint[1-6]" : 200},
               velocity_limit_sim={"joint[1-6]" :  200},
               stiffness={"joint[1-6]" : 2000},
               damping={"joint[1-6]" : 100}  ,
           ) ,
           "gripper_actuator": ImplicitActuatorCfg(
               joint_names_expr=["joint[7-8]"],
               effort_limit_sim={"joint[7-8]" : 200},
               velocity_limit_sim={"joint[7-8]" :  200},
               stiffness={"joint[7-8]" : 4500},
               damping={"joint[7-8]" : 100}  ,
           )
       },
)
