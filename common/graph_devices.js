'use strict';

// Collects MLGraph.devices of every graph built on the page for the badge.
const graphDevices = new Set();

export function getGraphDevices() {
  return [...graphDevices];
}

function notify() {
  window.dispatchEvent(
      new CustomEvent('webnn-graph-devices', {detail: getGraphDevices()}));
}

// Call before a model is rebuilt so devices of the old graph are dropped.
export function resetGraphDevices() {
  graphDevices.clear();
  notify();
}

if (typeof MLGraphBuilder !== 'undefined') {
  const build = MLGraphBuilder.prototype.build;
  MLGraphBuilder.prototype.build = async function(...args) {
    const graph = await build.apply(this, args);
    if (Array.isArray(graph.devices)) {
      graph.devices.forEach((device) => graphDevices.add(device));
      notify();
    }
    return graph;
  };
}
