// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { Selector } from "./Selector";

afterEach(cleanup);

describe("Selector aria-activedescendant", () => {
  const options = [
    { value: "alpha", label: "Alpha" },
    { value: "beta", label: "Beta", disabled: true },
    { value: "gamma", label: "Gamma" },
    { value: "delta", label: "Delta" },
  ];

  it("assigns deterministic option IDs and tracks aria-activedescendant across keyboard and hover", () => {
    const onChange = vi.fn();
    render(
      <Selector
        id="model-selector"
        label="Model"
        value="alpha"
        onChange={onChange}
        options={options}
      />,
    );

    const trigger = screen.getByRole("combobox", { name: "Model" });
    fireEvent.click(trigger);

    const listbox = screen.getByRole("listbox");
    const listboxId = listbox.id;
    expect(listboxId).toBe("model-selector-listbox");

    const renderedOptions = screen.getAllByRole("option");
    expect(renderedOptions.map((option) => option.id)).toEqual([
      `${listboxId}-option-0`,
      `${listboxId}-option-1`,
      `${listboxId}-option-2`,
      `${listboxId}-option-3`,
    ]);

    // Initially highlights selected option (index 0)
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-0`);
    expect(document.getElementById(listbox.getAttribute("aria-activedescendant")!)).toBe(
      renderedOptions[0],
    );

    // ArrowDown skips disabled index 1 -> moves to index 2
    fireEvent.keyDown(listbox, { key: "ArrowDown" });
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-2`);
    expect(renderedOptions[2].getAttribute("data-highlighted")).toBe("true");

    // End jumps to last enabled option (index 3)
    fireEvent.keyDown(listbox, { key: "End" });
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-3`);

    // ArrowUp moves to index 2
    fireEvent.keyDown(listbox, { key: "ArrowUp" });
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-2`);

    // Home jumps back to first enabled option (index 0)
    fireEvent.keyDown(listbox, { key: "Home" });
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-0`);

    // Hovering an enabled option updates aria-activedescendant; disabled option does not
    fireEvent.mouseEnter(renderedOptions[1]);
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-0`);

    fireEvent.mouseEnter(renderedOptions[3]);
    expect(listbox.getAttribute("aria-activedescendant")).toBe(`${listboxId}-option-3`);
  });

  it("omits aria-activedescendant when all options are disabled", () => {
    render(
      <Selector
        id="disabled-selector"
        label="Disabled options"
        value=""
        onChange={vi.fn()}
        options={[
          { value: "one", label: "One", disabled: true },
          { value: "two", label: "Two", disabled: true },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("combobox", { name: "Disabled options" }));
    const listbox = screen.getByRole("listbox");
    expect(listbox.getAttribute("aria-activedescendant")).toBeNull();
  });
});
