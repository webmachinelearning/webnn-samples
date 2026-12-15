'use strict';

import * as utils from '../common/utils.js';
import {buildWebGL2Pipeline} from './lib/webgl2/webgl2Pipeline.js';
import * as ui from '../common/ui.js';
import {SelfieSegmentationGeneral} from './selfie_segmentation_general.js';
import {SelfieSegmentationLandscape} from './selfie_segmentation_landscape.js';

const imgElement = document.getElementById('feedElement');
imgElement.src = './images/test.jpg';
const camElement = document.getElementById('feedMediaElement');
const outputCanvas = document.getElementById('outputCanvas');
let rafReq;
let isFirstTimeLoad = true;
let inputType = 'image';
let stream = null;
let netInstance;
let loadTime = 0;
let buildTime = 0;
let computeTime = 0;
let warmupTime = 0;
let camWarmedUp = false;
const FPS_WINDOW_MS = 1000;
let fpsWindowStart = 0;
let fpsFrames = 0;
let fpsComputeSum = 0;
const P90_WINDOW_MS = 30000;
let p90WindowStart = 0;
let p90WindowTimes = [];
let outputBuffer;
let modelChanged = false;
let backgroundImageSource = document.getElementById('00-img');
let backgroundType = 'image'; // 'none', 'blur', 'image'
let deviceType = 'cpu';
let resolutionType = '';
let dataType = 'float16';
const inputOptions = {
  mean: [127.5, 127.5, 127.5],
  std: [127.5, 127.5, 127.5],
  scaledFlag: false,
  inputResolution: [256, 144],
};

const disabledSelectors = ['#tabs > li', '.btn'];

/**
 * Select a data type for deviceType, and enable only the data type buttons
 * the device supports. The float16 models use float16 graph inputs/outputs
 * directly, and this sample prefers float16 on every device.
 * @param {String} requestedDataType optional data type to prefer instead.
 * @return {!Promise<?String>} the data type, or null if none is supported.
 */
function selectDataType(requestedDataType = null) {
  return utils.selectDataTypeForDevice(deviceType, {
    nativeFloat16IO: true,
    preferredDataType: requestedDataType || 'float16',
  });
}

$(document).ready(async () => {
  $('.icdisplay').hide();
  if (await utils.isWebNN()) {
    if (!(await startFromUrlParams())) $('#cpu').click();
  } else {
    console.log(utils.webNNNotSupportMessage());
    ui.addAlert(utils.webNNNotSupportMessageHTML());
  }
});

/**
 * Lets automated tests pick the configuration and start inference without
 * clicking, e.g. ?deviceType=gpu&resolution=landscape&input=camera.
 * Param names are case-insensitive, like those read by utils.getUrlParams().
 * @return {!Promise<boolean>} false if the params don't select a device and
 *     a resolution.
 */
async function startFromUrlParams() {
  const params = {};
  new URLSearchParams(location.search).forEach((value, key) => {
    params[key.toLowerCase()] = value;
  });
  const getParam = (name, allowed) => {
    const value = params[name.toLowerCase()];
    if (value === undefined) return null;
    if (allowed.includes(value)) return value;
    ui.addAlert(`Ignore the url param: '${name}', its value must be one ` +
        `of {${allowed.map((v) => `'${v}'`).join(', ')}}.`);
    return null;
  };
  const device = getParam('deviceType', ['cpu', 'gpu', 'npu']);
  const resolution = getParam('resolution', ['general', 'landscape']);
  const type = getParam('dataType', ['float16', 'float32']);
  const input = getParam('input', ['image', 'camera']);
  if (!device || !resolution) return false;

  // Wait for the window load event, which comes after the <img> load event.
  // The <img> load handler calls main(), which returns early while
  // resolutionType is unset, and Bootstrap syncs the button states on window
  // load, which would undo the changes below.
  if (document.readyState !== 'complete') {
    await new Promise((resolve) =>
      window.addEventListener('load', resolve, {once: true}));
  }
  deviceType = device;
  resolutionType = resolution;
  inputOptions.inputResolution =
      resolution === 'general' ? [256, 256] : [256, 144];
  for (const id of [deviceType, resolutionType]) {
    $(`#${id}`).prop('checked', true).parent().addClass('active')
        .siblings().removeClass('active');
  }
  // Apply the same data type rules and button states as a device click,
  // preferring the requested data type if the device offers it.
  const supportedDataType = await selectDataType(type);
  if (!supportedDataType) return true;
  if (type && type !== supportedDataType) {
    ui.addAlert(`Ignore the url param: 'dataType', '${type}' is not ` +
        `offered on WebNN (${deviceType.toUpperCase()}).`);
  }
  dataType = supportedDataType;
  // Rebuild the model in case a click during the wait above built another one.
  modelChanged = true;
  if (input === 'camera') {
    inputType = 'camera';
    $('#cam a').tab('show');
    $('#pickimage').hide();
  }
  await main();
  return true;
}

$('#backendBtns .btn').on('change', ui.disableWhilePending(async (e) => {
  modelChanged = true;
  if (inputType === 'camera') utils.stopCameraStream(rafReq, stream);
  deviceType = $(e.target).attr('id');
  // Select the device's preferred data type and disable unsupported ones.
  const supportedDataType = await selectDataType();
  if (!supportedDataType) return;
  dataType = supportedDataType;
  await main();
}, disabledSelectors));

$('#dataTypeBtns .btn').on('change', async (e) => {
  modelChanged = true;
  if (inputType === 'camera') utils.stopCameraStream(rafReq, stream);
  dataType = $(e.target).attr('id');
  await main();
});

$('#resolutionType').on('change', async (e) => {
  modelChanged = true;
  resolutionType = $(e.target).attr('id');
  if (resolutionType === 'general') {
    inputOptions.inputResolution = [256, 256];
  } else {
    inputOptions.inputResolution = [256, 144];
  }
  if (inputType === 'camera') utils.stopCameraStream(rafReq, stream);
  await main();
});

// Click trigger to do inference with <img> element
$('#img').click(async () => {
  if (inputType === 'camera') utils.stopCameraStream(rafReq, stream);
  inputType = 'image';
  $('#pickimage').show();
  $('.shoulddisplay').hide();
  await main();
});

$('#imageFile').change((e) => {
  const files = e.target.files;
  if (files.length > 0) {
    $('#feedElement').removeAttr('height');
    $('#feedElement').removeAttr('width');
    imgElement.src = URL.createObjectURL(files[0]);
  }
});

$('#feedElement').on('load', async () => {
  await main();
});

// Click trigger to do inference with <video> media element
$('#cam').click(async () => {
  inputType = 'camera';
  $('#pickimage').hide();
  $('.shoulddisplay').hide();
  await main();
});

$('#gallery .gallery-item').click(async (e) => {
  if ($(e.target).attr('id') == backgroundType) return;
  $('#gallery .gallery-item').removeClass('hl');
  $(e.target).parent().addClass('hl');
  const backgroundTypeId = $(e.target).attr('id');
  backgroundImageSource = document.getElementById(backgroundTypeId);
  if (backgroundTypeId === 'no-img') {
    backgroundType = 'none';
  } else if (backgroundTypeId === 'blur-img') {
    backgroundType = 'blur';
  } else {
    backgroundType = 'image';
  }
  const srcElement = inputType == 'image' ? imgElement : camElement;
  await drawOutput(outputBuffer, srcElement);
});

/**
 * This method is used to render live camera tab.
 */
async function renderCamStream() {
  if (!stream.active) return;
  // If the video element's readyState is 0, the video's width and height are 0.
  // So check the readState here to make sure it is greater than 0.
  if (camElement.readyState === 0) {
    rafReq = requestAnimationFrame(renderCamStream);
    return;
  }
  const inputCanvas = utils.getVideoFrame(camElement);
  let inputBuffer = utils.getInputTensor(camElement, inputOptions);
  if (dataType == 'float16') {
    inputBuffer = Float16Array.from(inputBuffer);
  }

  if (!camWarmedUp) {
    const warmupStart = performance.now();
    await netInstance.compute(inputBuffer);
    warmupTime = performance.now() - warmupStart;
    console.log(`  warm-up done in ${warmupTime.toFixed(2)} ms.`);
    $('#warmupTime').html(`${warmupTime.toFixed(2)} ms`);
    camWarmedUp = true;
    // Exclude camera startup and warm-up from the first window.
    p90WindowStart = performance.now();
    fpsWindowStart = p90WindowStart;
    fpsFrames = 0;
    fpsComputeSum = 0;
  }

  const start = performance.now();
  outputBuffer = await netInstance.compute(inputBuffer);
  if (dataType == 'float16') {
    outputBuffer = Float32Array.from(outputBuffer);
  }
  computeTime = performance.now() - start;
  console.log(`  done in ${computeTime.toFixed(2)} ms.`);

  showPerfResult();
  p90WindowTimes.push(computeTime);
  if (performance.now() - p90WindowStart >= P90_WINDOW_MS) {
    const p90 = utils.getPercentileValue(p90WindowTimes, 90);
    const median = utils.getMedianValue(p90WindowTimes);
    console.log(`  Median / P90 inference time (past ` +
        `${P90_WINDOW_MS / 1000}s): ${median.toFixed(2)} / ` +
        `${p90.toFixed(2)} ms`);
    showCameraMedian(median);
    showP90(p90, p90WindowTimes.length);
    p90WindowTimes = [];
    p90WindowStart = performance.now();
  }
  await drawOutput(outputBuffer, inputCanvas);
  fpsFrames++;
  fpsComputeSum += computeTime;
  const elapsed = performance.now() - fpsWindowStart;
  if (elapsed >= FPS_WINDOW_MS) {
    $('#fps').text(`${(fpsFrames * 1000 / elapsed).toFixed(0)} FPS`);
    $('#computeFps').text(
        `${(1000 / (fpsComputeSum / fpsFrames)).toFixed(0)} inference FPS`);
    fpsWindowStart = performance.now();
    fpsFrames = 0;
    fpsComputeSum = 0;
  }
  rafReq = requestAnimationFrame(renderCamStream);
}

async function drawOutput(outputBuffer, srcElement) {
  outputCanvas.width = srcElement.width;
  outputCanvas.height = srcElement.height;
  const pipeline = buildWebGL2Pipeline(
      srcElement,
      backgroundImageSource,
      backgroundType,
      inputOptions.inputResolution,
      outputCanvas,
      outputBuffer,
  );
  const postProcessingConfig = {
    smoothSegmentationMask: true,
    jointBilateralFilter: {sigmaSpace: 1, sigmaColor: 0.1},
    coverage: [0.5, 0.75],
    lightWrapping: 0.3,
    blendMode: 'screen',
  };
  pipeline.updatePostProcessingConfig(postProcessingConfig);
  await pipeline.render();
}

function showPerfResult(medianComputeTime = undefined) {
  $('#loadTime').html(`${loadTime.toFixed(2)} ms`);
  $('#buildTime').html(`${buildTime.toFixed(2)} ms`);
  if (medianComputeTime !== undefined) {
    $('#computeLabel').html('Median inference time:');
    $('#computeTime').html(`${medianComputeTime.toFixed(2)} ms`);
    $('#computeItem').attr('title',
        'Median compute() time over all measured runs, after warm-up.');
  } else {
    $('#computeLabel').html('Inference time:');
    $('#computeTime').html(`${computeTime.toFixed(2)} ms`);
    $('#computeItem').attr('title',
        'Duration of the latest compute() call only; excludes preprocessing ' +
        'and rendering.');
  }
}

/**
 * Shows the median inference time of the last finished camera window, or a
 * pending state when no window has finished yet.
 * @param {number=} median
 */
function showCameraMedian(median = undefined) {
  $('#medianItem').show();
  if (median === undefined) {
    $('#medianLabel').html(
        `Median inference time (per ${P90_WINDOW_MS / 1000}s):`);
    $('#medianTime').html('collecting...');
  } else {
    $('#medianLabel').html(
        `Median inference time (past ${P90_WINDOW_MS / 1000}s):`);
    $('#medianTime').html(`${median.toFixed(2)} ms`);
  }
}

/**
 * Shows the P90 inference time; without a value, shows a pending state for
 * the camera window that has not finished yet.
 * @param {number=} p90
 * @param {number=} samples
 */
function showP90(p90 = undefined, samples = undefined) {
  $('#p90Item').show();
  if (p90 === undefined) {
    $('#p90Label').html(`P90 inference time (per ${P90_WINDOW_MS / 1000}s):`);
    $('#p90Time').html('collecting...');
  } else {
    const suffix = samples ? ` (${samples} inferences)` : '';
    $('#p90Label').html(
        inputType === 'camera' ?
        `P90 inference time (past ${P90_WINDOW_MS / 1000}s):` :
        'P90 inference time:');
    $('#p90Time').html(`${p90.toFixed(2)} ms${suffix}`);
  }
}

export async function main() {
  try {
    if (resolutionType === '') return;
    ui.handleClick(disabledSelectors, true);
    if (isFirstTimeLoad) $('#hint').hide();
    const numRuns = utils.getUrlParams()[0];
    // Only do load() and build() when model first time loads,
    // there's new model choosed or device changed
    if (isFirstTimeLoad || modelChanged) {
      modelChanged = false;
      isFirstTimeLoad = false;
      // UI shows model loading progress
      ui.resetGraphDevices();
      await ui.showProgressComponent('current', 'pending', 'pending');
      let start = performance.now();
      netInstance =
        resolutionType == 'landscape' ?
          new SelfieSegmentationLandscape(deviceType, dataType) :
          new SelfieSegmentationGeneral(deviceType, dataType);
      const graph = await netInstance.load({deviceType});
      inputOptions.inputLayout = netInstance.layout;
      inputOptions.inputShape = netInstance.inputShape;
      console.log(`- Loading WebNN model: [${resolutionType}]
 deviceType: [${deviceType}] dataType: [${dataType}]
 preferredLayout: [${netInstance.layout}]`);
      loadTime = performance.now() - start;
      console.log(`  done in ${loadTime.toFixed(2)} ms.`);
      // UI shows model building progress
      await ui.showProgressComponent('done', 'current', 'pending');
      console.log('- Building... ');
      start = performance.now();
      await netInstance.build(graph);
      buildTime = performance.now() - start;
      console.log(`  done in ${buildTime.toFixed(2)} ms.`);
    }

    // UI shows inferencing progress
    await ui.showProgressComponent('done', 'done', 'current');
    if (inputType === 'image') {
      let inputBuffer = utils.getInputTensor(imgElement, inputOptions);
      if (dataType == 'float16') {
        inputBuffer = Float16Array.from(inputBuffer);
      }
      console.log('- Computing... ');
      const computeTimeArray = [];
      let medianComputeTime;
      let p90ComputeTime;

      // Do warm up
      const warmupStart = performance.now();
      outputBuffer = await netInstance.compute(inputBuffer);
      warmupTime = performance.now() - warmupStart;
      console.log(`  warm-up time: ${warmupTime.toFixed(2)} ms`);
      $('#warmupTime').html(`${warmupTime.toFixed(2)} ms`);
      if (dataType == 'float16') {
        outputBuffer = Float32Array.from(outputBuffer);
      }
      for (let i = 0; i < numRuns; i++) {
        const start = performance.now();
        await netInstance.compute(inputBuffer);
        computeTime = performance.now() - start;
        console.log(`  compute time ${i + 1}: ${computeTime.toFixed(2)} ms`);
        computeTimeArray.push(computeTime);
      }
      if (numRuns > 1) {
        medianComputeTime = utils.getMedianValue(computeTimeArray);
        console.log(
            `  median compute time: ${medianComputeTime.toFixed(2)} ms`);
        p90ComputeTime = utils.getPercentileValue(computeTimeArray, 90);
        console.log(
            `  P90 compute time: ${p90ComputeTime.toFixed(2)} ms`);
      }
      console.log('output: ', outputBuffer);
      await ui.showProgressComponent('done', 'done', 'done');
      $('#fps').hide();
      $('#computeFps').hide();
      ui.readyShowResultComponents();
      await drawOutput(outputBuffer, imgElement);
      showPerfResult(medianComputeTime);
      $('#medianItem').hide();
      if (p90ComputeTime !== undefined) {
        showP90(p90ComputeTime);
      } else {
        $('#p90Item').hide();
      }
    } else if (inputType === 'camera') {
      camWarmedUp = false;
      $('#fps').text('-- FPS');
      $('#computeFps').text('-- inference FPS');
      p90WindowTimes = [];
      showCameraMedian();
      showP90();
      stream = await utils.getMediaStream({
        width: inputOptions.inputResolution[0],
        height: inputOptions.inputResolution[1],
      });
      camElement.srcObject = stream;
      camElement.onloadedmediadata = await renderCamStream();
      await ui.showProgressComponent('done', 'done', 'done');
      $('#fps').show();
      $('#computeFps').show();
      ui.readyShowResultComponents();
    } else {
      throw Error(`Unknown inputType ${inputType}`);
    }
  } catch (error) {
    console.log(error);
    ui.addAlert(error.message);
  }
  ui.handleClick(disabledSelectors, false);
}
