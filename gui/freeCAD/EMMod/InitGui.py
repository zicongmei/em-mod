"""FreeCAD GUI initialization for the EM-MOD Workbench."""

import os
import FreeCAD
import FreeCADGui as Gui


class EMModWorkbench(Gui.Workbench):
    """FreeCAD Workbench for configuring and running em-mod EM simulations."""

    MenuText = "EM-MOD"
    ToolTip = (
        "PEC Time-Domain & Frequency-Domain EFIE Method of Moments "
        "(em-mod) simulation workbench"
    )
    Icon = os.path.join(os.path.dirname(__file__), "icons", "emmod_workbench.svg")

    def Initialize(self):
        import commands

        commands.register_commands()
        self.command_list = [
            "EMMod_NewSimulation",
            "EMMod_EditSetup",
            "EMMod_ExportMesh",
            "EMMod_RunSimulation",
            "EMMod_EstimateResources",
            "EMMod_ViewResults",
        ]
        self.appendToolbar("EM-MOD", self.command_list)
        self.appendMenu("&EM-MOD", self.command_list)

    def Activated(self):
        FreeCAD.Console.PrintMessage("EM-MOD Workbench activated.\n")

    def Deactivated(self):
        pass

    def GetClassName(self):
        return "Gui::PythonWorkbench"


Gui.addWorkbench(EMModWorkbench())
