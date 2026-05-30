from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import sympy as sp
from sympy import symbols, diff, simplify, latex, sympify
import os

app = Flask(__name__, static_folder=".")
CORS(app)

x, y = symbols("x y")


def parse_equation(equation: str):
    eq_parts = equation.split("=", 1)
    if len(eq_parts) != 2:
        raise ValueError('Equation must contain "=". Example: x^2 + y^2 = 25')
    lhs_str = eq_parts[0].strip().replace("^", "**")
    rhs_str = eq_parts[1].strip().replace("^", "**")
    lhs = sympify(lhs_str, locals={"x": x, "y": y})
    rhs = sympify(rhs_str, locals={"x": x, "y": y})
    return lhs, rhs


def build_steps(lhs, rhs, dFdx_expr, dFdy_expr, derivative_expr, label, respect_to):
    steps = []
    diff_var = "x" if respect_to == "x" else "y"
    dep_var = "y" if respect_to == "x" else "x"

    steps.append({
        "stepNumber": 1,
        "title": "Write the Implicit Equation",
        "description": "Start with the given implicit equation relating x and y.",
        "latex": f"{latex(lhs)} = {latex(rhs)}"
    })

    steps.append({
        "stepNumber": 2,
        "title": f"Differentiate Both Sides with respect to {diff_var}",
        "description": (
            f"Apply d/d{diff_var} to both sides. Since {dep_var} is a function of {diff_var}, "
            f"use the chain rule when differentiating terms involving {dep_var}."
        ),
        "latex": f"\\frac{{d}}{{d{diff_var}}}\\left[{latex(lhs)}\\right] = \\frac{{d}}{{d{diff_var}}}\\left[{latex(rhs)}\\right]"
    })

    if respect_to == "x":
        chain_str = f"{latex(dFdx_expr)} + \\left({latex(dFdy_expr)}\\right)\\frac{{dy}}{{dx}}"
    else:
        chain_str = f"\\left({latex(dFdx_expr)}\\right)\\frac{{dx}}{{dy}} + {latex(dFdy_expr)}"

    steps.append({
        "stepNumber": 3,
        "title": "Apply Chain Rule and Differentiate",
        "description": (
            f"Differentiate each term. Terms with {dep_var} require the chain rule: "
            f"multiply by d{dep_var}/d{diff_var}."
        ),
        "latex": f"{chain_str} = 0"
    })

    if respect_to == "x":
        steps.append({
            "stepNumber": 4,
            "title": "Group Terms with dy/dx",
            "description": "Move all terms with dy/dx to one side.",
            "latex": (
                f"\\frac{{\\partial F}}{{\\partial x}} + \\frac{{\\partial F}}{{\\partial y}} \\cdot \\frac{{dy}}{{dx}} = 0"
                f"\\quad \\Rightarrow \\quad {latex(dFdx_expr)} + \\left({latex(dFdy_expr)}\\right)\\frac{{dy}}{{dx}} = 0"
            )
        })
        steps.append({
            "stepNumber": 5,
            "title": "Isolate dy/dx",
            "description": "Move the dy/dx term to one side and divide.",
            "latex": f"\\left({latex(dFdy_expr)}\\right)\\frac{{dy}}{{dx}} = -{latex(dFdx_expr)}"
        })
        steps.append({
            "stepNumber": 6,
            "title": "Solve for dy/dx",
            "description": "Divide both sides to obtain the derivative.",
            "latex": f"\\frac{{dy}}{{dx}} = -\\frac{{{latex(dFdx_expr)}}}{{{latex(dFdy_expr)}}}"
        })
    else:
        steps.append({
            "stepNumber": 4,
            "title": "Group Terms with dx/dy",
            "description": "Move all terms with dx/dy to one side.",
            "latex": (
                f"\\frac{{\\partial F}}{{\\partial x}} \\cdot \\frac{{dx}}{{dy}} + \\frac{{\\partial F}}{{\\partial y}} = 0"
                f"\\quad \\Rightarrow \\quad \\left({latex(dFdx_expr)}\\right)\\frac{{dx}}{{dy}} + {latex(dFdy_expr)} = 0"
            )
        })
        steps.append({
            "stepNumber": 5,
            "title": "Isolate dx/dy",
            "description": "Move the dx/dy term to one side and divide.",
            "latex": f"\\left({latex(dFdx_expr)}\\right)\\frac{{dx}}{{dy}} = -{latex(dFdy_expr)}"
        })
        steps.append({
            "stepNumber": 6,
            "title": "Solve for dx/dy",
            "description": "Divide both sides to obtain the derivative.",
            "latex": f"\\frac{{dx}}{{dy}} = -\\frac{{{latex(dFdy_expr)}}}{{{latex(dFdx_expr)}}}"
        })

    steps.append({
        "stepNumber": 7,
        "title": "Simplified Result",
        "description": "Simplify the expression to its final form.",
        "latex": (
            f"\\frac{{dy}}{{dx}} = {latex(derivative_expr)}"
            if respect_to == "x"
            else f"\\frac{{dx}}{{dy}} = {latex(derivative_expr)}"
        )
    })

    return steps


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/differentiate", methods=["POST"])
def differentiate():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data received."}), 400

    equation = data.get("equation", "").strip()
    respect_to = data.get("respectTo", "x")
    x_val = data.get("xValue")
    y_val = data.get("yValue")

    if not equation:
        return jsonify({"success": False, "error": "Equation is required."}), 400

    try:
        lhs, rhs = parse_equation(equation)
        F = lhs - rhs

        dFdx_expr = diff(F, x)
        dFdy_expr = diff(F, y)

        if respect_to == "x":
            if dFdy_expr == 0:
                return jsonify({"success": False, "error": "∂F/∂y = 0 — cannot compute dy/dx (division by zero)."}), 200
            derivative_expr = simplify(-dFdx_expr / dFdy_expr)
            label = "dy/dx"
            label_latex = "\\frac{dy}{dx}"
        else:
            if dFdx_expr == 0:
                return jsonify({"success": False, "error": "∂F/∂x = 0 — cannot compute dx/dy (division by zero)."}), 200
            derivative_expr = simplify(-dFdy_expr / dFdx_expr)
            label = "dx/dy"
            label_latex = "\\frac{dx}{dy}"

        steps = build_steps(lhs, rhs, dFdx_expr, dFdy_expr, derivative_expr, label, respect_to)

        result = {
            "success": True,
            "derivativeLabel": label,
            "derivativeLabelLatex": label_latex,
            "derivativeLatex": latex(derivative_expr),
            "dFdxLatex": latex(dFdx_expr),
            "dFdyLatex": latex(dFdy_expr),
            "lhsLatex": latex(lhs),
            "rhsLatex": latex(rhs),
            "steps": steps,
        }

        if x_val is not None and y_val is not None:
            try:
                x_num = float(x_val)
                y_num = float(y_val)
                num_val = float(dFdx_expr.subs([(x, x_num), (y, y_num)]))
                den_val = float(dFdy_expr.subs([(x, x_num), (y, y_num)]))

                if respect_to == "x":
                    if den_val == 0:
                        result["slopeLatex"] = "\\text{undefined (vertical tangent)}"
                        result["numericalSlope"] = None
                    else:
                        slope = round(-num_val / den_val, 6)
                        result["numericalSlope"] = slope
                        result["slopeLatex"] = str(round(slope, 4))
                else:
                    if num_val == 0:
                        result["slopeLatex"] = "\\text{undefined (vertical tangent)}"
                        result["numericalSlope"] = None
                    else:
                        slope = round(-den_val / num_val, 6)
                        result["numericalSlope"] = slope
                        result["slopeLatex"] = str(round(slope, 4))

                sub_latex = (
                    f"{label_latex}\\Big|_{{x={x_num},\\, y={y_num}}} = "
                    f"\\frac{{{latex(dFdx_expr)}}}{{{latex(dFdy_expr)}}}"
                    f"\\Bigg|_{{x={x_num},\\, y={y_num}}} = {result['slopeLatex']}"
                )
                steps.append({
                    "stepNumber": len(steps) + 1,
                    "title": "Substitute Values",
                    "description": f"Substitute x = {x_num}, y = {y_num} into the derivative.",
                    "latex": sub_latex
                })
            except Exception as e:
                result["slopeError"] = str(e)

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Server running at http://localhost:{port}")
    print("Open index.html in your browser or visit http://localhost:{port}")
    app.run(debug=True, host="0.0.0.0", port=port)
